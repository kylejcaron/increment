"""Numeric snapshot of the public behaviour of pre-launch planning in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/planning_old.json.xz``; a path ending in ``.xz`` is written and read compressed.
Recording, comparing and the command line are shared with the other reference scripts:
``_record.py`` beside this file.

    python planning_old.py write <path.json>      record every call's public output
    python planning_old.py compare <path>         recompute and print every difference; exit 1 if any
    python planning_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The feature is sample size, power and smallest detectable effect before launch:
``increment.power.required_sample_size``, ``achieved_power``, ``minimum_detectable_effect``
and ``power_curve``; ``Baseline``, ``PowerDesign`` and ``ArmPlanningProcedure``; and
``increment.workflows.planning_baseline``, which reads a baseline from a pilot through any
reader. Sizing for exact conversion, quantiles, sequential plans, switchbacks and segment
contrasts belongs to those units' own scripts; here each has one call per documented
combination.

Public entry points: ``increment``, ``increment.estimators``, ``increment.power``,
``increment.workflows``, ``increment.artifacts`` and ``increment.errors``. Three names are not
public, being exported by no package root: ``QuantileBaseline`` (``increment.power.core``) and
``QuantileMetric`` (``increment.semantics.models``), which a public refusal tells a user to call,
and ``planned_enclosure`` (``increment.power.core``), a diagnostic that only
``directed.planned_enclosure`` calls and that is not carried into the new package.
Inputs are literal or seeded; the warehouse path runs on an in-memory DuckDB database and
files are written only inside a temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import datetime as dt
import math
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from increment import (
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    InferenceSpec,
    Method,
    MethodSpec,
    MetricSpec,
    Randomized,
    UptakeSpec,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.errors import IncrementWarning
from increment.estimators import (
    AlwaysValid,
    AsymptoticMean,
    Baseline,
    FixedInference,
    IndependentBernoulliOrder,
    JointReveal,
    ParallelAssignment,
    PowerDesign,
    PredeclaredAdjustment,
    PredictivePrior,
    ScalarMeanModel,
    SequentialCell,
    SequentialCompliancePolicy,
    SequentialModel,
    SequentialRegistration,
    SharedScheduleOrder,
    SummaryStats,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.power import (
    AnalysisAxes,
    ArmPlanningProcedure,
    FamilyPolicy,
    MetricCapabilities,
    PlanningFamilyExpansion,
    PowerCurve,
    PowerResult,
    RelativeDecisionPolicy,
    SwitchbackConversionBaseline,
    achieved_power,
    joint_q_power_fixed,
    joint_q_power_random,
    minimum_detectable_effect,
    power_curve,
    required_sample_size,
    segment_pairwise_achieved_power,
    segment_pairwise_minimum_detectable_effect,
    segment_pairwise_required_sample_size,
    switchback_profile_plan,
    switchback_required_blocks_or_units,
)
from increment.power.core import QuantileBaseline
from increment.semantics.models import QuantileMetric
from increment.workflows import export_moments, planning_baseline

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Shared helpers: what a planner reads from a baseline and from each solver.
# --------------------------------------------------------------------------------------

STD = ArmPlanningProcedure.standard


def _v(value: Any) -> Any:
    """An input given directly, or a zero-argument function that builds it inside ``attempt``."""
    return value() if callable(value) else value


def size(lift: Any, baseline: Any, procedure: Any = None, design: Any = None, **kw: Any) -> Any:
    return attempt(
        lambda: required_sample_size(lift, _v(baseline), _v(procedure), _v(design), **kw)
    )


def power(
    n: Any, lift: Any, baseline: Any, procedure: Any = None, design: Any = None, **kw: Any
) -> Any:
    return attempt(lambda: achieved_power(n, lift, _v(baseline), _v(procedure), _v(design), **kw))


def mde(n: Any, baseline: Any, procedure: Any = None, design: Any = None, **kw: Any) -> Any:
    return attempt(
        lambda: minimum_detectable_effect(n, _v(baseline), _v(procedure), _v(design), **kw)
    )


def three(
    baseline: Any,
    procedure: Any = None,
    design: Any = None,
    *,
    lift: Any = 0.02,
    n: Any = 25_000,
    **kw: Any,
) -> dict[str, Any]:
    """The three solvers on one baseline, procedure and design."""
    return {
        "size": size(lift, baseline, procedure, design, **kw),
        "power": power(n, lift, baseline, procedure, design, **kw),
        "mde": mde(n, baseline, procedure, design, **kw),
    }


def described(baseline: Any) -> Any:
    """A baseline as a planner reads it: its fields, derived variance and saved form."""

    def read() -> dict[str, Any]:
        built = _v(baseline)
        return {
            "class": type(built).__name__,
            "fields": built,
            "design_effect": built.design_effect,
            "effective_var": built.effective_var,
            "saved": built.model_dump_json(),
        }

    return attempt(read)


def curve_rows(**arguments: Any) -> Any:
    return attempt(lambda: power_curve(**arguments).to_dicts())


def mean_baseline(**fields: Any) -> Any:
    """The guide's mean metric: control mean 20, per-unit variance 400."""
    return Baseline(mean=20.0, var=400.0, **fields)


def sequential(metric_type: str = "mean", **options: Any) -> Any:
    return STD(metric_type, inference=InferenceSpec(kind="asymptotic_mean"), **options)


def procedure_with(base: Any = None, **parts: Any) -> Any:
    """A standard procedure with named parts replaced, validated as a new procedure.

    ``standard()`` fixes an unsegmented, unadjusted total view; other plans use the full
    constructor, here by replacing parts of a standard procedure's own dump.
    """
    fields = dict((base if base is not None else STD("mean")).model_dump())
    for name, value in parts.items():
        current = fields.get(name)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            fields[name] = {**current, **value}
        else:
            fields[name] = value
    return ArmPlanningProcedure(**fields)


def coded_warnings(thunk: Callable[[], Any]) -> dict[str, Any]:
    """A result with each coded warning raised while computing it and the warning's context."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = attempt(thunk)
    return {
        "result": result,
        "warnings": [
            {"code": item.message.code, "context": norm(dict(item.message.context))}
            for item in caught
            if isinstance(item.message, IncrementWarning)
        ],
    }


# --------------------------------------------------------------------------------------
# docs/guides/power-analysis.md, as written
# --------------------------------------------------------------------------------------


@call("guide.conversion_size", "Guide: 10% rate, 10% lift, sized by the runtime's count decision")
def _() -> Any:
    plan = required_sample_size(
        relative_lift=0.10,
        baseline=Baseline.from_proportion(0.10),
        procedure=ArmPlanningProcedure.standard("conversion"),
    )
    return {
        "plan": plan,
        "printed": [plan.n_per_arm, plan.n_total, plan.power_basis],
        "power_text": f"power={plan.power:.4f} in [{plan.power_lower:.4f}, {plan.power_upper:.4f}]",
    }


@call("guide.mean_three_solvers", "Guide: size, power and detectable lift of a mean metric")
def _() -> Any:
    baseline = Baseline(mean=20.0, var=400.0)
    return {
        "size": size(0.02, baseline, design=PowerDesign(power=0.80, allocation=0.5)),
        "power": power(25_000, 0.02, baseline),
        "mde": mde(25_000, baseline),
    }


def cuped_pilot() -> pd.DataFrame:
    """The guide's synthetic revenue pilot: one row per user, nonbuyers included."""
    rng = np.random.default_rng(42)
    n = 4_000
    purchase_chance = rng.beta(0.1, 0.4, n)
    return pd.DataFrame(
        {
            "user": range(n),
            "arm": ["control", "treatment"] * (n // 2),
            "pre_revenue": 20 * rng.binomial(1, purchase_chance),
            "revenue": 20 * rng.binomial(1, purchase_chance),
        }
    )


def cuped_pilot_binding(frame: Any) -> Any:
    return from_frame(
        frame,
        shape="summary",
        unit="user",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(
                name="revenue",
                type="mean",
                decision_method=Method.cuped(covariates="pre_revenue"),
            )
        ],
    )


@call("guide.cuped_pilot", "Guide: will CUPED help; baseline from a pilot, MDE and power at 10,000")
def _() -> Any:
    experiment, reader = cuped_pilot_binding(cuped_pilot())
    cuped = planning_baseline(experiment, reader, "revenue")
    plain = cuped.model_copy(update={"cuped_rho": 0.0})
    out: dict[str, Any] = {"baseline": described(cuped)}
    for label, candidate in [("Unadjusted", plain), ("CUPED", cuped)]:
        detectable = mde(10_000, candidate)
        reached = power(10_000, 0.07, candidate)
        out[label] = {"mde": detectable, "power": reached}
        out[f"{label}:printed"] = attempt(
            lambda c=candidate: (
                f"MDE {minimum_detectable_effect(10_000, c).mde_relative:.1%}, "
                f"power at +7% {achieved_power(10_000, 0.07, c).power:.1%}"
            )
        )
    return out


def latency_pilot() -> pd.DataFrame:
    """The guide's rounded lognormal latency pilot, 200 units per arm."""
    latency = np.round(np.random.default_rng(3).lognormal(3.0, 0.5, 400), 2)
    return pd.DataFrame(
        {"unit": range(400), "group": ["control", "treatment"] * 200, "latency": latency}
    )


def latency_baseline() -> Any:
    experiment, reader = from_frame(
        latency_pilot(),
        shape="summary",
        unit="unit",
        group="group",
        control="control",
        metrics=[{"name": "latency", "type": "quantile", "quantile": 0.5}],
    )
    return planning_baseline(experiment, reader, "latency")


@call("guide.quantile_save_reload", "Guide: a quantile baseline saved, restored and planned again")
def _() -> Any:
    baseline = latency_baseline()
    text = baseline.model_dump_json()
    restored = Baseline.model_validate_json(text)
    stripped = baseline.model_dump_json(exclude={"pilot_values"})
    return {
        "baseline": described(baseline),
        "restored_class": type(restored).__name__,
        "restored_equal": restored == baseline,
        "restored_python": attempt(
            lambda: Baseline.model_validate(baseline.model_dump()) == baseline
        ),
        "original": three(baseline, lift=0.10, n=500),
        "restored": three(restored, lift=0.10, n=500),
        "without_pilot_values": attempt(lambda: Baseline.model_validate_json(stripped)),
    }


@call("guide.curves", "Guide: power grid with durations, and an MDE grid over target powers")
def _() -> Any:
    baseline = Baseline(mean=20.0, var=400.0)
    curve = power_curve(
        n_per_arm=[5_000, 10_000, 20_000],
        relative_lift=[0.01, 0.02, 0.05],
        baseline=baseline,
        units_per_week=50_000,
    )
    mde_curve = power_curve(
        n_per_arm=[5_000, 10_000, 20_000],
        target_power=[0.80, 0.90],
        baseline=baseline,
    )
    return {"curve": curve.to_frame(), "mde_curve": mde_curve.to_frame()}


@call(
    "guide.sequential_size", "Guide: asymptotic_mean plan over 14 equal looks, and what to declare"
)
def _() -> Any:
    baseline = Baseline(mean=20.0, var=400.0)
    procedure = ArmPlanningProcedure.standard(
        "mean", inference=InferenceSpec(kind="asymptotic_mean")
    )
    sized = required_sample_size(0.02, baseline, procedure, planned_looks=14)
    return {"sized": sized, "runtime_inference": sized.inference_to_declare}


@call("guide.switchback_profile_plan", "Guide: bounded conversion grid for two depots, seed 37")
def _() -> Any:
    delivery = SwitchbackConversionBaseline(
        assignment=SwitchbackAssignment(
            sequence=SharedScheduleOrder(probability_ct=0.8),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3),
        ),
        metric="on_time",
        control_group="control",
        treatment_group="treatment",
        roster=("east", "west"),
        cycles_per_unit=1,
        untreated_risk=0.60,
    )
    study_plan = AnalysisPlan(primary=["on_time"], alternative="greater", alpha=0.05)
    delivery_plan = switchback_profile_plan(
        delivery,
        study_plan,
        metrics=[MetricSpec(name="on_time", type="conversion", preferred_direction="increase")],
        sizes=(32, 96, 192),
        effects=(0.10,),
        target_power=0.8,
        repetitions=512,
        seed=37,
    )
    crossing = delivery_plan.grid_size(0.10)
    return {
        "printed": [crossing.status, crossing.value],
        "grid": attempt(lambda: delivery_plan.to_frame(backend="polars")),
    }


@call("guide.baseline_constructors", "Guide: each way to build a baseline, and what it plans")
def _() -> Any:
    builders: dict[str, Callable[[], Any]] = {
        "moments": lambda: Baseline(mean=20.0, var=400.0),
        "proportion": lambda: Baseline.from_proportion(0.5),
        "summary": lambda: Baseline.from_summary(SummaryStats(n=50, mean=20.0, var=400.0)),
        "ratio": lambda: Baseline.from_ratio(
            mean_num=10.0, mean_den=4.0, var_num=25.0, var_den=2.0, cov_num_den=3.0
        ),
        "absorption": lambda: Baseline.from_absorption(mean=20.0, var=400.0, icc=0.3),
    }
    return {
        name: {"baseline": described(build), **three(build, lift=0.05, n=20_000)}
        for name, build in builders.items()
    }


@call("guide.design_adjustments", "Guide: CUPED, compliance, trigger rate and cluster fields")
def _() -> Any:
    variants: dict[str, Callable[[], Any]] = {
        "plain": mean_baseline,
        "cuped_rho": lambda: mean_baseline(cuped_rho=0.6),
        "compliance": lambda: mean_baseline(compliance=0.4),
        "trigger_rate": lambda: mean_baseline(trigger_rate=0.3),
        "clustered": lambda: mean_baseline(
            cluster_icc=0.05, avg_cluster_size=50.0, cluster_size_cv=0.4
        ),
        "clustered_triggered": lambda: mean_baseline(
            cluster_icc=0.2,
            avg_cluster_size=10.0,
            trigger_rate=0.2,
            cluster_participation=0.5,
        ),
    }
    return {
        name: {"baseline": described(build), **three(build, lift=0.05, n=20_000)}
        for name, build in variants.items()
    }


@call(
    "guide.secondary_and_guardrail", "Guide: Bonferroni-at-q/m secondary and full-alpha guardrail"
)
def _() -> Any:
    return {
        "primary": three(mean_baseline),
        "secondary": three(mean_baseline, lambda: STD(role="secondary", secondaries=3, q=0.10)),
        "guardrail_increase": three(
            mean_baseline, lambda: STD(role="guardrail", preferred_direction="increase")
        ),
        "guardrail_decrease": three(
            mean_baseline,
            lambda: STD(role="guardrail", preferred_direction="decrease"),
            lift=-0.02,
        ),
        "guardrail_explicit_one_sided": three(
            mean_baseline, lambda: STD(role="guardrail", alternative="greater")
        ),
    }


# --------------------------------------------------------------------------------------
# docs/reference/planning-methods.md, as written
# --------------------------------------------------------------------------------------


@call("reference.noisy_log_guard", "Reference: the log-scale guard sets a size above power alone")
def _() -> Any:
    noisy = Baseline(mean=1.0, var=100.0)  # standard deviation ten times the mean
    return {
        "size": size(4.0, noisy),
        "size_is_417": attempt(lambda: required_sample_size(4.0, noisy).n_per_arm == 417),
        "power_at_316": power(316, 4.0, noisy),
        "power_at_416": power(416, 4.0, noisy),
        "power_at_417": power(417, 4.0, noisy),
        "mde_at_50": mde(50, noisy),
        "power_at_50": power(50, 4.0, noisy),
        "mde_at_417": mde(417, noisy),
    }


def heavy_pilot() -> np.ndarray:
    return np.random.default_rng(0).lognormal(0.0, 2.0, 1_000)  # heavy-tailed


def latency_experiment(groups: Any, values: Any) -> Any:
    frame = pd.DataFrame({"unit": range(len(values)), "group": groups, "latency": values})
    return from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="group",
        control="control",
        metrics=[{"name": "latency", "type": "quantile", "quantile": 0.5}],
    )


@call(
    "reference.heavy_quantile_plan",
    "Reference: quantile size set by the guard, checked by resampling",
)
def _() -> Any:
    pilot = heavy_pilot()
    heavy_baseline = planning_baseline(*latency_experiment("control", pilot), "latency")
    with warnings.catch_warnings(record=True) as planning_warnings:
        warnings.simplefilter("always")
        heavy_plan = required_sample_size(5.0, heavy_baseline)  # a sixfold median

    def unavailable_share(n_per_arm: int, relative_lift: float, draws: int = 40, seed: int = 1):
        rng = np.random.default_rng(seed)
        unavailable = 0
        for _ in range(draws):
            drawn = rng.choice(pilot, 2 * n_per_arm, replace=False)
            drawn[n_per_arm:] *= 1.0 + relative_lift
            groups = ["control"] * n_per_arm + ["treatment"] * n_per_arm
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", IncrementWarning)
                (cell,) = run(*latency_experiment(groups, drawn)).readout()
            if cell.failure_code == "estimation.engine.lift_guard":
                unavailable += cell.reason == "delta_method_unreliable"
        return unavailable / draws

    return {
        "plan": heavy_plan,
        "printed": [heavy_plan.n_per_arm, [w.message.code for w in planning_warnings]],
        "warning_context": [norm(dict(w.message.context)) for w in planning_warnings],
        "power_alone": coded_warnings(lambda: achieved_power(28, 5.0, heavy_baseline)),
        "share_at_plan": attempt(lambda: unavailable_share(heavy_plan.n_per_arm, 5.0)),
        "share_at_100": attempt(lambda: unavailable_share(100, 5.0)),
    }


@call(
    "reference.shifted_null_mde", "Reference: an MDE against a 3% null composes back to 80% power"
)
def _() -> Any:
    baseline = Baseline(mean=20.0, var=400.0)
    null_lift = 0.03
    shifted = ArmPlanningProcedure.standard("mean", null_lift=null_lift)
    shifted_mde = minimum_detectable_effect(5_000, baseline, shifted)
    relative_lift = null_lift + (1 + null_lift) * shifted_mde.mde_relative
    composed = achieved_power(5_000, relative_lift, baseline, shifted)
    return {
        "shifted_mde": shifted_mde,
        "relative_lift": relative_lift,
        "composed": composed,
        "isclose": math.isclose(composed.power, 0.80, abs_tol=1e-9),
        "mde_alone": power(5_000, shifted_mde.mde_relative, baseline, shifted),
        "negative_null": three(baseline, lambda: STD("mean", null_lift=-0.03), n=5_000),
        "partial_compliance": three(
            lambda: mean_baseline(compliance=0.5), lambda: STD("mean", null_lift=0.03), n=5_000
        ),
    }


@call("reference.cluster_design_effect", "Reference: ten clusters of ten, 20 triggered, ICC 0.2")
def _() -> Any:
    def clusters(participation: float) -> Any:
        return mean_baseline(
            avg_cluster_size=10.0,
            cluster_icc=0.2,
            trigger_rate=0.2,
            cluster_participation=participation,
        )

    return {
        "five_contribute": described(lambda: clusters(0.5)),
        "ten_contribute": described(lambda: clusters(1.0)),
        "five_contribute_solved": three(lambda: clusters(0.5), lift=0.2, n=4_000),
        "ten_contribute_solved": three(lambda: clusters(1.0), lift=0.2, n=4_000),
        "unequal_sizes": described(
            lambda: mean_baseline(avg_cluster_size=10.0, cluster_icc=0.2, cluster_size_cv=0.5)
        ),
    }


@call(
    "reference.pilot_variance_bound", "Reference: 80% chi-square bound at 50, 5,000, 10 and 5 units"
)
def _() -> Any:
    return {
        f"n={n}": attempt(
            lambda n=n: Baseline.from_summary(SummaryStats(n=n, mean=20.0, var=400.0)).var / 400.0
        )
        for n in (50, 5_000, 10, 5)
    }


@call("reference.solver_signatures", "Reference: the documented positional and keyword arguments")
def _() -> Any:
    baseline = mean_baseline()
    procedure = STD("mean", alpha=0.01)
    design = PowerDesign(power=0.9, allocation=0.4)
    return {
        "size_positional": attempt(lambda: required_sample_size(0.02, baseline, procedure, design)),
        "size_keywords": attempt(
            lambda: required_sample_size(
                relative_lift=0.02, baseline=baseline, procedure=procedure, design=design
            )
        ),
        "power_positional": attempt(
            lambda: achieved_power(25_000, 0.02, baseline, procedure, design)
        ),
        "power_keywords": attempt(
            lambda: achieved_power(
                n_per_arm=25_000,
                relative_lift=0.02,
                baseline=baseline,
                procedure=procedure,
                design=design,
            )
        ),
        "mde_positional": attempt(
            lambda: minimum_detectable_effect(25_000, baseline, procedure, design)
        ),
        "mde_keywords": attempt(
            lambda: minimum_detectable_effect(
                n_per_arm=25_000, baseline=baseline, procedure=procedure, design=design
            )
        ),
        "planned_looks_positional": attempt(
            lambda: required_sample_size(0.02, baseline, procedure, design, 14)  # type: ignore[misc]
        ),
        "alpha_is_not_a_solver_argument": attempt(
            lambda: required_sample_size(0.02, baseline, alpha=0.01)  # type: ignore[call-arg]
        ),
        "curve_positional": attempt(lambda: power_curve([5_000], baseline)),  # type: ignore[misc]
    }


@call("reference.result_fields", "Reference: every PowerResult field for each kind of plan")
def _() -> Any:
    results: dict[str, Callable[[], Any]] = {
        "fixed_mean": lambda: required_sample_size(0.02, mean_baseline()),
        "clustered": lambda: required_sample_size(
            0.05, mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0)
        ),
        "triggered": lambda: required_sample_size(0.02, mean_baseline(trigger_rate=0.3)),
        "sequential": lambda: achieved_power(
            5_000, 0.05, mean_baseline(), sequential(), planned_looks=3
        ),
        "enumerated": lambda: achieved_power(200, 0.5, Baseline.from_proportion(0.10)),
        "quantile": lambda: achieved_power(500, 0.10, latency_baseline()),
        "no_companion_mde": lambda: achieved_power(50, 4.0, Baseline(mean=1.0, var=100.0)),
    }

    def fields(build: Callable[[], Any]) -> dict[str, Any]:
        result = build()
        return {
            "result": result,
            "planned_for": result.planned_for,
            "dump": result.model_dump(),
            "saved": result.model_dump_json(),
            "text": str(result),
            "repr": repr(result),
            "restored_equal": PowerResult.model_validate_json(result.model_dump_json()) == result,
        }

    return {name: attempt(lambda b=build: fields(b)) for name, build in results.items()}


# --------------------------------------------------------------------------------------
# Options of ArmPlanningProcedure.standard
# --------------------------------------------------------------------------------------


def ratio_baseline(**fields: Any) -> Any:
    return Baseline.from_ratio(
        mean_num=10.0, mean_den=4.0, var_num=25.0, var_den=2.0, cov_num_den=3.0, **fields
    )


def dense_rate(metric_type: str = "conversion") -> Any:
    """A rate whose count lattice is too large to enumerate: planned by the closed form."""
    return Baseline(mean=0.5, var=0.25, metric_type=metric_type)


def sparse_rate(metric_type: str = "conversion") -> Any:
    """A rate planned by replaying the runtime's count decision."""
    return Baseline(mean=0.10, var=0.09, metric_type=metric_type)


def labelled(name: str, value: Any) -> str:
    return f"{name}={value!r}"


def procedure_sweep(
    name: str, values: Any, *, baseline: Any = mean_baseline, **solve: Any
) -> dict[str, Any]:
    """One ``standard()`` option at each value: the compiled procedure and the three solvers."""
    out: dict[str, Any] = {}
    for value in values:

        def build(value: Any = value) -> Any:
            return STD("mean", **{name: value})

        compiled = attempt(
            lambda: {
                "compiled_alpha": build().compiled_alpha,
                "compiled_tail_alpha": build().compiled_tail_alpha,
                "routing_tail_alpha": build().routing_tail_alpha,
            }
        )
        out[labelled(name, value)] = (
            compiled if "$raised" in compiled else {**compiled, **three(baseline, build, **solve)}
        )
    return out


@call("options.metric_type", "standard(metric_type): each metric kind with its matching baseline")
def _() -> Any:
    return {
        "mean": three(mean_baseline, lambda: STD("mean")),
        "ratio": three(ratio_baseline, lambda: STD("ratio"), lift=0.05, n=20_000),
        "conversion_dense": three(dense_rate, lambda: STD("conversion"), lift=0.01, n=200_000),
        "retention_dense": three(
            lambda: dense_rate("retention"), lambda: STD("retention"), lift=0.01, n=200_000
        ),
        "conversion_sparse": {
            "power": power(200, 0.5, sparse_rate, lambda: STD("conversion")),
            "mde": mde(300, sparse_rate, lambda: STD("conversion")),
        },
        "retention_sparse": {
            "power": power(200, 0.5, lambda: sparse_rate("retention"), lambda: STD("retention")),
            "mde": mde(300, lambda: sparse_rate("retention"), lambda: STD("retention")),
        },
        "quantile": three(latency_baseline, lambda: STD("quantile"), lift=0.10, n=500),
        "unknown": attempt(lambda: STD("total")),  # type: ignore[arg-type]
        "default_is_mean": attempt(lambda: STD() == STD("mean")),
    }


@call("options.metric_type_mismatch", "a procedure's metric kind against another kind of baseline")
def _() -> Any:
    return {
        "mean_procedure_rate_baseline": three(sparse_rate, lambda: STD("mean"), lift=0.1, n=2_000),
        "ratio_procedure_mean_baseline": three(mean_baseline, lambda: STD("ratio")),
        "conversion_procedure_mean_baseline": three(mean_baseline, lambda: STD("conversion")),
        "conversion_procedure_ratio_baseline": three(ratio_baseline, lambda: STD("conversion")),
        "retention_procedure_conversion_baseline": {
            "power": power(200, 0.5, sparse_rate, lambda: STD("retention"))
        },
        "quantile_procedure_mean_baseline": three(mean_baseline, lambda: STD("quantile")),
        "mean_procedure_quantile_baseline": three(
            latency_baseline, lambda: STD("mean"), lift=0.1, n=500
        ),
    }


@call("options.default_procedure", "procedure omitted: the baseline's metric kind selects it")
def _() -> Any:
    cases: dict[str, tuple[Callable[[], Any], Callable[[], Any], float, int]] = {
        "mean": (mean_baseline, lambda: STD("mean"), 0.02, 25_000),
        "ratio": (ratio_baseline, lambda: STD("ratio"), 0.05, 20_000),
        "conversion": (dense_rate, lambda: STD("conversion"), 0.01, 200_000),
        "retention": (lambda: dense_rate("retention"), lambda: STD("retention"), 0.01, 200_000),
        "quantile": (latency_baseline, lambda: STD("quantile"), 0.10, 500),
        "clustered": (
            lambda: mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0),
            lambda: STD("mean", clustered=True),
            0.05,
            20_000,
        ),
        "cluster_size_only": (
            lambda: mean_baseline(avg_cluster_size=50.0),
            lambda: STD("mean", clustered=True),
            0.05,
            20_000,
        ),
    }
    out: dict[str, Any] = {}
    for name, (baseline, procedure, lift, n) in cases.items():
        omitted = three(baseline, lift=lift, n=n)
        out[name] = {
            "omitted": omitted,
            "same_as_explicit": omitted == three(baseline, procedure, lift=lift, n=n),
        }
    return out


@call("options.alpha", "alpha: default, typical, both ends of (0, 1) and just outside")
def _() -> Any:
    values = (0.05, 0.01, 0.10, 0.001, 1e-12, 1e-300, 5e-324, 0.999, 0.0, 1.0, -0.05, 1.5)
    out = procedure_sweep("alpha", values)
    out["alpha=nan"] = attempt(lambda: STD(alpha=math.nan))
    out["one_sided_alpha=0.499"] = three(
        mean_baseline, lambda: STD(alpha=0.499, alternative="greater")
    )
    out["one_sided_alpha=0.5"] = attempt(lambda: STD(alpha=0.5, alternative="greater"))
    out["two_sided_alpha=0.5"] = three(mean_baseline, lambda: STD(alpha=0.5))
    return out


@call("options.alternative", "alternative: each side against a lift on each side of the null")
def _() -> Any:
    out: dict[str, Any] = {}
    for alternative in ("two-sided", "greater", "less"):
        for lift in (0.02, -0.02):
            out[f"{alternative}:lift={lift}"] = three(
                mean_baseline, lambda a=alternative: STD(alternative=a), lift=lift
            )
    out["unknown"] = attempt(lambda: STD(alternative="both"))  # type: ignore[arg-type]
    out["none"] = attempt(lambda: STD(alternative=None))  # type: ignore[arg-type]
    return out


@call("options.comparisons", "comparisons: Bonferroni split of alpha across treatment arms")
def _() -> Any:
    out = procedure_sweep("comparisons", (1, 2, 3, 10, 1000, 0, -1, 1.5, "2", None))
    out["one_sided:comparisons=3"] = three(
        mean_baseline, lambda: STD(comparisons=3, alternative="greater")
    )
    out["alone:alpha=0.05/3"] = three(mean_baseline, lambda: STD(alpha=0.05 / 3))
    return out


@call("options.null_lift", "null_lift: zero, shifted either way, the -1 floor and beyond")
def _() -> Any:
    out = procedure_sweep(
        "null_lift", (0.0, 0.03, -0.03, 0.5, 100.0, -0.999, -1.0, -1.5, math.inf), lift=0.06
    )
    out["null_lift=nan"] = attempt(lambda: STD(null_lift=math.nan))
    shifted = lambda: STD(null_lift=0.03)  # noqa: E731
    out["lift_at_null"] = three(mean_baseline, shifted, lift=0.03)
    out["lift_below_null"] = three(mean_baseline, shifted, lift=0.0)
    out["lift_next_float_above_null"] = three(
        mean_baseline, shifted, lift=math.nextafter(0.03, 1.0), n=10**9
    )
    out["zero_lift_zero_null"] = three(mean_baseline, lift=0.0)
    for alternative in ("greater", "less"):
        for lift in (0.06, 0.0):
            out[f"{alternative}:lift={lift}"] = three(
                mean_baseline,
                lambda a=alternative: STD(null_lift=0.03, alternative=a),
                lift=lift,
            )
    return out


@call("options.role_secondary", "role='secondary': secondaries, q and comparisons set the level")
def _() -> Any:
    def secondary(**options: Any) -> Callable[[], Any]:
        return lambda: STD(role="secondary", **options)

    out: dict[str, Any] = {}
    for count in (1, 3, 10):
        out[f"secondaries={count}"] = three(mean_baseline, secondary(secondaries=count))
    for q in (0.10, 0.05, 0.20, 0.999, 1e-9):
        out[f"q={q!r}"] = three(mean_baseline, secondary(secondaries=3, q=q))
    out["comparisons=2"] = three(mean_baseline, secondary(secondaries=3, comparisons=2))
    out["alpha_is_the_member_level"] = attempt(
        lambda: {
            alpha: {
                "compiled_alpha": STD(role="secondary", secondaries=3, alpha=alpha).compiled_alpha,
                "member_alpha": STD(role="secondary", secondaries=3, alpha=alpha).member_alpha,
                "routing_tail_alpha": STD(
                    role="secondary", secondaries=3, alpha=alpha
                ).routing_tail_alpha,
            }
            for alpha in (0.05, 0.01)
        }
    )
    out["alpha_does_not_move_a_mean"] = three(mean_baseline, secondary(secondaries=3, alpha=0.01))
    out["one_sided"] = three(mean_baseline, secondary(secondaries=3, alternative="greater"))
    out["alone:alpha=0.10/3"] = three(mean_baseline, lambda: STD(alpha=0.10 / 3))
    out["q_alone:secondaries=1"] = three(mean_baseline, lambda: STD(alpha=0.10))
    for label, options in {
        "missing_count": {},
        "secondaries=0": {"secondaries": 0},
        "secondaries=-2": {"secondaries": -2},
        "q=0.0": {"secondaries": 3, "q": 0.0},
        "q=1.0": {"secondaries": 3, "q": 1.0},
    }.items():
        out[label] = attempt(secondary(**options))
    out["count_without_role"] = attempt(lambda: STD(secondaries=3))
    out["unknown_role"] = attempt(lambda: STD(role="tertiary"))  # type: ignore[arg-type]
    return out


@call(
    "options.role_guardrail", "role='guardrail': full alpha, one-sided from the declared direction"
)
def _() -> Any:
    def guardrail(**options: Any) -> Callable[[], Any]:
        return lambda: STD(role="guardrail", **options)

    return {
        "increase": three(mean_baseline, guardrail(preferred_direction="increase")),
        "decrease": three(mean_baseline, guardrail(preferred_direction="decrease"), lift=-0.02),
        "increase_wrong_side": three(
            mean_baseline, guardrail(preferred_direction="increase"), lift=-0.02
        ),
        "explicit_less": three(mean_baseline, guardrail(alternative="less"), lift=-0.02),
        "direction_and_matching_alternative": three(
            mean_baseline, guardrail(preferred_direction="increase", alternative="greater")
        ),
        "comparisons_do_not_split": three(
            mean_baseline, guardrail(preferred_direction="increase", comparisons=3)
        ),
        "alone:one_sided_alpha=0.05": three(mean_baseline, lambda: STD(alternative="greater")),
        "conflict": attempt(guardrail(preferred_direction="increase", alternative="less")),
        "neutral": attempt(guardrail(preferred_direction="neutral")),
        "neutral_with_alternative": three(
            mean_baseline, guardrail(preferred_direction="neutral", alternative="greater")
        ),
        "no_direction": attempt(guardrail()),
        "unknown_direction": attempt(guardrail(preferred_direction="up")),
        "direction_without_role": attempt(lambda: STD(preferred_direction="increase")),
    }


@call("options.clustered", "clustered: declared or not, against unit and cluster baselines")
def _() -> Any:
    cluster = lambda: mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0)  # noqa: E731
    solve = {"lift": 0.05, "n": 20_000}
    return {
        "clustered_cluster_baseline": three(cluster, lambda: STD(clustered=True), **solve),
        "unclustered_cluster_baseline": three(cluster, lambda: STD(clustered=False), **solve),
        "clustered_unit_baseline": three(mean_baseline, lambda: STD(clustered=True), **solve),
        "unclustered_unit_baseline": three(mean_baseline, lambda: STD(clustered=False), **solve),
        "unclustered_size_cv_only": three(
            lambda: mean_baseline(cluster_size_cv=0.5), lambda: STD(clustered=False), **solve
        ),
        "unclustered_participation_only": three(
            lambda: mean_baseline(cluster_participation=1.0), lambda: STD(), **solve
        ),
    }


@call("options.value_scale", "value_scale: the solvers plan a relative decision only")
def _() -> Any:
    return {
        "relative": three(mean_baseline, lambda: STD(value_scale="relative")),
        "absolute": three(mean_baseline, lambda: STD(value_scale="absolute")),
        "absolute_curve": curve_rows(
            n_per_arm=[5_000],
            relative_lift=[0.02],
            baseline=mean_baseline(),
            procedure=STD(value_scale="absolute"),
        ),
        "unknown": attempt(lambda: STD(value_scale="log")),  # type: ignore[arg-type]
    }


@call("options.inference", "inference: fixed, asymptotic_mean, and declarations planning refuses")
def _() -> Any:
    solve = {"lift": 0.05, "n": 5_000}

    def spec(**fields: Any) -> Callable[[], Any]:
        return lambda: STD("mean", inference=InferenceSpec(kind="asymptotic_mean", **fields))

    return {
        "fixed": three(mean_baseline, lambda: STD(inference=None), **solve),
        "asymptotic_mean": three(mean_baseline, spec(), planned_looks=3, **solve),
        "always_valid": attempt(lambda: STD(inference=InferenceSpec(kind="always_valid"))),
        "with_expected_size": attempt(spec(expected_decision_sample_size=10_000)),
        "with_segments": attempt(spec(segments={"store": ("north", "south")})),
        "always_valid_with_segments": attempt(
            lambda: STD(
                inference=InferenceSpec(kind="always_valid", segments={"store": ("north",)})
            )
        ),
        "unknown_kind": attempt(lambda: STD(inference=InferenceSpec(kind="group_sequential"))),  # type: ignore[arg-type]
        "kind_as_text": attempt(lambda: STD(inference="asymptotic_mean")),  # type: ignore[arg-type]
        "fixed_inference_object": attempt(lambda: STD(inference=FixedInference())),  # type: ignore[arg-type]
        "declared_back": attempt(
            lambda: STD(
                inference=achieved_power(
                    5_000, 0.05, mean_baseline(), sequential(), planned_looks=3
                ).inference_to_declare
            )
        ),
    }


@call(
    "options.planned_looks",
    "planned_looks: validated at a fixed horizon, a schedule when sequential",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for looks in (None, 1, 5, 0, -3, 2.5, True, "3", np.int64(4)):
        out[f"fixed:{looks!r}"] = three(mean_baseline, planned_looks=looks)
    for looks in (None, 1, 2, 3, 14):
        out[f"sequential:{looks!r}"] = {
            "power": power(5_000, 0.05, mean_baseline, sequential, planned_looks=looks),
            "mde": mde(5_000, mean_baseline, sequential, planned_looks=looks),
        }
    for looks in (257, 0, 2.5, True):
        out[f"sequential:{looks!r}"] = power(
            5_000, 0.05, mean_baseline, sequential, planned_looks=looks
        )
    out["sequential_size:1"] = size(0.05, mean_baseline, sequential, planned_looks=1)
    out["sequential_size:3"] = size(0.05, mean_baseline, sequential, planned_looks=3)
    out["more_looks_than_units"] = power(4, 0.5, mean_baseline, sequential, planned_looks=14)
    return out


@call(
    "options.conversion_inference",
    "conversion_inference: auto and finite_sample, and where refused",
)
def _() -> Any:
    def mode(value: Any, metric_type: str = "conversion", **options: Any) -> Callable[[], Any]:
        return lambda: STD(metric_type, conversion_inference=value, **options)

    return {
        "auto": {
            "power": power(100, 0.5, sparse_rate, mode("auto")),
            "mde": mde(100, sparse_rate, mode("auto")),
        },
        "finite_sample": {
            "power": power(100, 0.5, sparse_rate, mode("finite_sample")),
            "mde": mde(100, sparse_rate, mode("finite_sample")),
        },
        "auto_dense": three(dense_rate, mode("auto"), lift=0.01, n=200_000),
        "finite_sample_retention": {
            "power": power(
                100, 0.5, lambda: sparse_rate("retention"), mode("finite_sample", "retention")
            ),
        },
        "finite_sample_mean": attempt(mode("finite_sample", "mean")),
        "finite_sample_ratio": attempt(mode("finite_sample", "ratio")),
        "finite_sample_quantile": attempt(mode("finite_sample", "quantile")),
        "finite_sample_clustered": attempt(mode("finite_sample", clustered=True)),
        "finite_sample_sequential": attempt(
            mode("finite_sample", inference=InferenceSpec(kind="asymptotic_mean"))
        ),
        "finite_sample_cuped_baseline": power(
            100, 0.5, lambda: Baseline.from_proportion(0.10, cuped_rho=0.3), mode("finite_sample")
        ),
        "finite_sample_absorbed_baseline": power(
            100,
            0.5,
            lambda: Baseline(mean=0.10, var=0.09, icc=0.2, metric_type="conversion"),
            mode("finite_sample"),
        ),
        "unknown": attempt(mode("delta_method")),
    }


@call(
    "options.compliance_policy",
    "compliance=: a sequential uptake policy, refused at a fixed horizon",
)
def _() -> Any:
    policy = lambda: SequentialCompliancePolicy(alpha=0.05)  # noqa: E731
    return {
        "fixed_horizon": attempt(lambda: STD(compliance=policy())),
        "sequential_secondary": {
            "power": power(
                5_000,
                0.05,
                mean_baseline,
                lambda: sequential(role="secondary", secondaries=2, compliance=policy()),
                planned_looks=3,
            )
        },
        "sequential_secondary_family_policy": attempt(
            lambda: {
                "without": sequential(role="secondary", secondaries=2).compiled_alpha,
                "with": sequential(
                    role="secondary", secondaries=2, compliance=policy()
                ).compiled_alpha,
                "in_family": sequential(
                    role="secondary",
                    secondaries=2,
                    compliance=SequentialCompliancePolicy(alpha=0.05, family=True),
                ).compiled_alpha,
            }
        ),
    }


# --------------------------------------------------------------------------------------
# Options of PowerDesign and of the solver arguments
# --------------------------------------------------------------------------------------


@call("options.design_power", "PowerDesign.power: default, typical, both ends and just outside")
def _() -> Any:
    out: dict[str, Any] = {"default": three(mean_baseline, design=PowerDesign)}
    for target in (0.80, 0.90, 0.50, 0.051, 0.05, 0.04, 1e-9, 0.999999, 1 - 1e-12):
        out[f"power={target!r}"] = three(
            mean_baseline, design=lambda t=target: PowerDesign(power=t)
        )
    for target in (0.0, 1.0, 1.5, -0.1, math.nan, "0.9", None):
        out[f"power={target!r}"] = attempt(lambda t=target: PowerDesign(power=t))
    return out


@call(
    "options.design_allocation",
    "PowerDesign.allocation: treatment share and the control size it implies",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for share in (0.5, 0.2, 0.8, 0.01, 0.99, 1 / 3, 1e-9, 1 - 1e-9):
        out[f"allocation={share!r}"] = three(
            mean_baseline, design=lambda s=share: PowerDesign(allocation=s), n=1_000
        )
    for share in (0.0, 1.0, -0.2, 1.2, math.nan, "0.5", None):
        out[f"allocation={share!r}"] = attempt(lambda s=share: PowerDesign(allocation=s))
    out["odd_size_rounds_control_up"] = {
        f"n={n}": power(n, 0.5, mean_baseline, design=lambda: PowerDesign(allocation=0.7))
        for n in (2, 3, 7, 10)
    }
    return out


@call("options.design_forms", "design: a PowerDesign, a mapping, unknown fields and wrong types")
def _() -> Any:
    return {
        "mapping": three(mean_baseline, design={"power": 0.9, "allocation": 0.4}),
        "same_as_object": three(mean_baseline, design={"power": 0.9, "allocation": 0.4})
        == three(mean_baseline, design=PowerDesign(power=0.9, allocation=0.4)),
        "empty_mapping": three(mean_baseline, design={}),
        "unknown_field": attempt(lambda: PowerDesign(power=0.9, alpha=0.01)),  # type: ignore[call-arg]
        "unknown_field_in_mapping": three(mean_baseline, design={"power": 0.9, "alpha": 0.01}),
        "number": three(mean_baseline, design=0.9),
        "text": three(mean_baseline, design="0.9"),
        "frozen": attempt(lambda: setattr(PowerDesign(), "power", 0.9)),
        "dump": attempt(lambda: PowerDesign(power=0.9).model_dump()),
    }


@call(
    "options.n_per_arm", "n_per_arm: the floor of two, large counts and values that are not counts"
)
def _() -> Any:
    out: dict[str, Any] = {}
    values = (
        2, 1, 0, -5, 3, 10**9, 2**53 + 1, 2**62, 10**30, 100.0, True, np.int32(100),
        np.uint8(200), np.float64(100.0), "100", None, Fraction(100), Decimal(100),
    )  # fmt: skip
    for n in values:
        out[f"n={n!r}"] = {"power": power(n, 0.5, mean_baseline), "mde": mde(n, mean_baseline)}
    triggered = lambda: mean_baseline(trigger_rate=0.3)  # noqa: E731
    for n in (6, 7):
        out[f"trigger_rate=0.3:n={n}"] = {
            "power": power(n, 0.5, triggered),
            "mde": mde(n, triggered),
        }
    for n in (19, 20):
        out[f"quantile:n={n}"] = {
            "power": power(n, 0.5, latency_baseline),
            "mde": mde(n, latency_baseline),
        }
    out["curve:n=1"] = curve_rows(n_per_arm=[1], relative_lift=[0.5], baseline=mean_baseline())
    out["curve:trigger_rate=0.3:n=6"] = curve_rows(
        n_per_arm=[6], relative_lift=[0.5], baseline=mean_baseline(trigger_rate=0.3)
    )
    return out


@call("options.relative_lift", "relative_lift: either sign, the null, the -1 floor and non-numbers")
def _() -> Any:
    out: dict[str, Any] = {}
    values = (
        0.02, -0.02, 1e-9, 5.0, 1e6, 1e300, -0.999999, 0.0, -0.0, -1.0, -2.0, math.nan,
        math.inf, -math.inf, "0.02", None, Decimal("0.02"), Fraction(1, 50), np.float32(0.02),
        True, 1,
    )  # fmt: skip
    for lift in values:
        out[f"lift={lift!r}"] = {
            "size": size(lift, mean_baseline),
            "power": power(25_000, lift, mean_baseline),
        }
    return out


@call(
    "options.bounded_rates", "a rate metric's alternative and null rates: below, at and above one"
)
def _() -> Any:
    # A CUPED credit keeps a rate metric on the closed-form route, so these read the
    # Bernoulli variance shape and its rate checks without replaying the count decision.
    def rate(p: float, **fields: Any) -> Callable[[], Any]:
        return lambda: Baseline.from_proportion(p, cuped_rho=0.3, **fields)

    out: dict[str, Any] = {}
    for lift in (0.2, 0.25, math.nextafter(0.25, 1.0), 0.5, -0.5):
        out[f"p=0.8:lift={lift!r}"] = {
            "size": size(lift, rate(0.8)),
            "power": power(200, lift, rate(0.8)),
        }
    out["p=0.8:mde"] = {f"n={n}": mde(n, rate(0.8)) for n in (20, 200, 20_000)}
    out["p=0.8:mde_less"] = mde(200, rate(0.8), lambda: STD("conversion", alternative="less"))
    for null_lift in (0.2, 0.25, math.nextafter(0.25, 1.0), 0.3):
        out[f"p=0.8:null_lift={null_lift!r}"] = three(
            rate(0.8), lambda v=null_lift: STD("conversion", null_lift=v), lift=0.1, n=200
        )
    out["p=0.8:null_lift=0.25:less"] = three(
        rate(0.8),
        lambda: STD("conversion", null_lift=0.25, alternative="less"),
        lift=0.1,
        n=2_000,
    )
    for mean in (1.0, 1.5, 0.999999, 1e-9):
        out[f"mean={mean!r}"] = three(
            lambda m=mean: Baseline(mean=m, var=0.09, cuped_rho=0.3, metric_type="conversion"),
            lift=0.0000005,
            n=2_000,
        )
    out["compliance=0.5:lift=0.5"] = three(
        lambda: Baseline(
            mean=0.8, var=0.16, cuped_rho=0.3, compliance=0.5, metric_type="conversion"
        ),
        lift=0.5,
        n=2_000,
    )
    out["compliance=0.5:lift=0.6"] = three(
        lambda: Baseline(
            mean=0.8, var=0.16, cuped_rho=0.3, compliance=0.5, metric_type="conversion"
        ),
        lift=0.6,
        n=2_000,
    )
    out["declared_variance_scales_the_shape"] = three(
        lambda: Baseline(mean=0.8, var=0.32, cuped_rho=0.3, metric_type="conversion"),
        lift=0.1,
        n=2_000,
    )
    return out


# --------------------------------------------------------------------------------------
# Options of Baseline and its constructors
# --------------------------------------------------------------------------------------


def baseline_sweep(
    field: str, values: Any, *, lift: float = 0.05, n: int = 20_000, **fixed: Any
) -> dict[str, Any]:
    """One ``Baseline`` field at each value: the baseline, and the three solvers if it is valid."""
    out: dict[str, Any] = {}
    for value in values:

        def build(value: Any = value) -> Any:
            return mean_baseline(**{**fixed, field: value})

        read = described(build)
        out[labelled(field, value)] = (
            read if "$raised" in read else {"baseline": read, **three(build, lift=lift, n=n)}
        )
    return out


@call(
    "options.baseline_mean_var",
    "Baseline.mean and .var: positive, tiny, huge, zero, negative, non-finite",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for mean in (20.0, 1e-300, 1e300, 5e-324, 0.0, -1.0, math.nan, math.inf, "20", None, True):
        build = lambda m=mean: Baseline(mean=m, var=400.0)  # noqa: E731
        read = described(build)
        out[f"mean={mean!r}"] = (
            read if "$raised" in read else {"baseline": read, **three(build, lift=0.05, n=20_000)}
        )
    for var in (400.0, 1e-300, 1e300, 5e-324, 0.0, -1.0, math.nan, math.inf, "400", None):
        build = lambda v=var: Baseline(mean=20.0, var=v)  # noqa: E731
        read = described(build)
        out[f"var={var!r}"] = (
            read if "$raised" in read else {"baseline": read, **three(build, lift=0.05, n=20_000)}
        )
    out["missing_var"] = attempt(lambda: Baseline(mean=20.0))  # type: ignore[call-arg]
    out["unknown_field"] = described(lambda: Baseline(mean=20.0, var=400.0, sd=20.0))  # type: ignore[call-arg]
    out["frozen"] = attempt(lambda: setattr(mean_baseline(), "mean", 21.0))
    return out


@call(
    "options.baseline_cuped_rho",
    "Baseline.cuped_rho: either sign, the open ends of (-1, 1) and outside",
)
def _() -> Any:
    out = baseline_sweep(
        "cuped_rho", (0.0, 0.5, -0.5, 0.999999, -0.999999, 1.0, -1.0, 1.5, math.nan)
    )
    out["sign_does_not_matter"] = three(lambda: mean_baseline(cuped_rho=0.5)) == three(
        lambda: mean_baseline(cuped_rho=-0.5)
    )
    return out


@call("options.baseline_compliance", "Baseline.compliance: (0, 1], the ends and outside")
def _() -> Any:
    out = baseline_sweep("compliance", (1.0, 0.5, 0.01, 1e-9, 0.0, 1.01, -0.5, math.nan))
    out["decrease:compliance=0.5"] = three(lambda: mean_baseline(compliance=0.5), lift=-0.05)
    out["decrease_past_floor:compliance=0.5"] = three(
        lambda: mean_baseline(compliance=0.5), lift=-0.999, n=200
    )
    out["less:compliance=0.5"] = three(
        lambda: mean_baseline(compliance=0.5), lambda: STD(alternative="less"), lift=-0.05
    )
    return out


@call(
    "options.baseline_trigger_rate", "Baseline.trigger_rate: (0, 1], analyzed and assigned counts"
)
def _() -> Any:
    out = baseline_sweep("trigger_rate", (1.0, 0.5, 0.3, 0.01, 1e-9, 0.0, 1.01, -0.5, math.nan))
    out["analyzed_counts_round"] = {
        f"n={n}": power(n, 0.5, lambda: mean_baseline(trigger_rate=0.3)) for n in (7, 8, 9, 10, 15)
    }
    out["unequal_allocation"] = three(
        lambda: mean_baseline(trigger_rate=0.3), design=lambda: PowerDesign(allocation=0.7)
    )
    return out


@call("options.baseline_icc", "Baseline.icc: an absorbed factor's share, [0, 1)")
def _() -> Any:
    out = baseline_sweep("icc", (0.0, 0.3, 0.999, 1.0, -0.1, 1.5, math.nan))
    out["from_absorption"] = {
        f"icc={icc!r}": described(lambda i=icc: Baseline.from_absorption(20.0, 400.0, i))
        for icc in (0.0, 0.3, 0.999, 1.0, -0.1)
    }
    out["with_cuped_rho"] = three(lambda: mean_baseline(icc=0.3, cuped_rho=0.5))
    return out


@call("options.baseline_cluster_icc", "Baseline.cluster_icc: [0, 1), with a cluster size above one")
def _() -> Any:
    out = baseline_sweep(
        "cluster_icc", (0.0, 0.05, 0.5, 0.999, 1.0, -0.1, math.nan), avg_cluster_size=50.0
    )
    out["without_cluster_size"] = described(lambda: mean_baseline(cluster_icc=0.05))
    return out


@call(
    "options.baseline_avg_cluster_size",
    "Baseline.avg_cluster_size: at least one; cluster counts ceil",
)
def _() -> Any:
    out = baseline_sweep(
        "avg_cluster_size",
        (1.0, 1.5, 2.0, 50.0, 7.3, 1e6, 0.5, 0.0, -1.0, math.inf, math.nan),
        cluster_icc=0.0,
    )
    out["with_icc"] = baseline_sweep("avg_cluster_size", (1.5, 50.0, 1e6), cluster_icc=0.05)
    out["clusters_ceil_per_arm"] = {
        f"n={n}": power(
            n,
            0.5,
            lambda: mean_baseline(cluster_icc=0.05, avg_cluster_size=7.0),
            design=lambda: PowerDesign(allocation=0.6),
        )
        for n in (14, 15, 21, 22, 700)
    }
    return out


@call(
    "options.baseline_cluster_size_cv",
    "Baseline.cluster_size_cv: non-negative spread of cluster sizes",
)
def _() -> Any:
    return baseline_sweep(
        "cluster_size_cv",
        (0.0, 0.4, 1.0, 3.0, -0.1, math.inf, math.nan),
        cluster_icc=0.05,
        avg_cluster_size=50.0,
    )


@call(
    "options.baseline_cluster_participation",
    "Baseline.cluster_participation: required when triggered and clustered",
)
def _() -> Any:
    triggered = {"cluster_icc": 0.2, "avg_cluster_size": 10.0, "trigger_rate": 0.2}
    out = baseline_sweep(
        "cluster_participation",
        (None, 1.0, 0.5, 0.25, 0.2, 0.19, 0.01, 0.0, 1.1, -0.5, math.nan, math.inf),
        lift=0.2,
        n=4_000,
        **triggered,
    )
    out["untriggered"] = baseline_sweep(
        "cluster_participation",
        (None, 1.0, 0.5),
        cluster_icc=0.2,
        avg_cluster_size=10.0,
    )
    out["triggered_without_clusters"] = baseline_sweep(
        "cluster_participation", (None, 1.0, 0.5), trigger_rate=0.2
    )
    # One unit per contributing cluster: ICC is not identified there.
    out["one_unit_per_cluster"] = {
        "icc=0.2": described(
            lambda: mean_baseline(
                **{**triggered, "cluster_participation": 1.0, "avg_cluster_size": 5.0}
            )
        ),
        "icc=0.0": described(
            lambda: mean_baseline(
                cluster_icc=0.0, avg_cluster_size=5.0, trigger_rate=0.2, cluster_participation=1.0
            )
        ),
        "rounded_ratios": described(
            lambda: mean_baseline(
                cluster_icc=0.0,
                avg_cluster_size=3.0,
                trigger_rate=0.1,
                cluster_participation=0.3,
            )
        ),
    }
    out["represented_clusters_floor"] = {
        f"n={n}": power(
            n, 0.5, lambda: mean_baseline(**{**triggered, "cluster_participation": 0.5})
        )
        for n in (20, 30, 39, 40, 50)
    }
    return out


@call(
    "options.baseline_metric_type",
    "Baseline.metric_type: each kind, its saved form and its default plan",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for metric_type in ("mean", "ratio", "conversion", "retention", "quantile", "total", None):
        build = lambda t=metric_type: Baseline(mean=0.5, var=0.25, metric_type=t)  # noqa: E731
        read = described(build)
        out[f"metric_type={metric_type!r}"] = (
            read if "$raised" in read else {"baseline": read, **three(build, lift=0.01, n=200_000)}
        )
    return out


@call(
    "options.from_summary", "Baseline.from_summary: pilot size, confidence, CUPED and metric kind"
)
def _() -> Any:
    def summary(
        n: Any = 50, mean: Any = 20.0, var: Any = 400.0, **options: Any
    ) -> Callable[[], Any]:
        return lambda: Baseline.from_summary(SummaryStats(n=n, mean=mean, var=var), **options)

    out: dict[str, Any] = {}
    for n in (2, 3, 50, 5_000, 10**9, 1, 0):
        out[f"n={n}"] = described(summary(n))
    for confidence in (0.80, 0.50, 0.95, 1e-9, 1 - 1e-12, 0.0, 1.0, -0.1, math.nan):
        out[f"confidence={confidence!r}"] = described(summary(confidence=confidence))
    out["confidence_positional"] = attempt(
        lambda: Baseline.from_summary(SummaryStats(n=50, mean=20.0, var=400.0), 0.0, 0.95)  # type: ignore[misc]
    )
    out["cuped_rho"] = described(summary(cuped_rho=0.5))
    out["cuped_rho_positional"] = described(
        lambda: Baseline.from_summary(SummaryStats(n=50, mean=20.0, var=400.0), 0.5)
    )
    for metric_type in ("conversion", "retention", "ratio", "quantile"):
        out[f"metric_type={metric_type}"] = described(
            summary(mean=0.5, var=0.25, metric_type=metric_type)
        )
    out["zero_variance"] = described(summary(var=0.0))
    out["negative_variance"] = described(summary(var=-1.0))
    out["zero_mean"] = described(summary(mean=0.0))
    out["mapping"] = attempt(lambda: Baseline.from_summary({"n": 50, "mean": 20.0, "var": 400.0}))  # type: ignore[arg-type]
    out["solved"] = three(summary(), lift=0.05, n=20_000)
    return out


@call(
    "options.from_proportion",
    "Baseline.from_proportion: rates inside (0, 1), at the ends and outside",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for p in (0.10, 0.5, 0.999, 1e-9, 0.0, 1.0, 1.2, -0.1, math.nan):
        out[f"p={p!r}"] = described(lambda p=p: Baseline.from_proportion(p))
    out["cuped_rho"] = described(lambda: Baseline.from_proportion(0.10, cuped_rho=0.5))
    out["cuped_rho_solved"] = three(
        lambda: Baseline.from_proportion(0.10, cuped_rho=0.5), lift=0.10, n=15_000
    )
    return out


@call(
    "options.from_ratio",
    "Baseline.from_ratio: linearized variance, degenerate and non-finite moments",
)
def _() -> Any:
    def ratio(*moments: Any, **options: Any) -> Callable[[], Any]:
        return lambda: Baseline.from_ratio(*moments, **options)

    cases: dict[str, Callable[[], Any]] = {
        "typical": ratio(10.0, 4.0, 25.0, 2.0, 3.0),
        "negative_covariance": ratio(10.0, 4.0, 25.0, 2.0, -3.0),
        "constant_denominator": ratio(10.0, 4.0, 25.0, 0.0, 0.0),
        "cuped_rho": ratio(10.0, 4.0, 25.0, 2.0, 3.0, cuped_rho=0.5),
        "cuped_rho_positional": ratio(10.0, 4.0, 25.0, 2.0, 3.0, 0.5),
        # Numerator exactly proportional to the denominator: no residual variance.
        "proportional": ratio(10.0, 4.0, 12.5, 2.0, 5.0),
        # Proportional up to one unit in the last place of the covariance.
        "near_proportional": ratio(10.0, 4.0, 12.5, 2.0, math.nextafter(5.0, 0.0)),
        "near_proportional_thirds": ratio(1.0, 3.0, 1.0 / 9.0, 1.0, 1.0 / 3.0),
        "negative_residual": ratio(10.0, 4.0, 12.5, 2.0, 6.0),
        "zero_denominator_mean": ratio(10.0, 0.0, 25.0, 2.0, 3.0),
        "negative_denominator_mean": ratio(10.0, -4.0, 25.0, 2.0, 3.0),
        "zero_numerator_mean": ratio(0.0, 4.0, 25.0, 2.0, 3.0),
        "negative_numerator_mean": ratio(-10.0, 4.0, 25.0, 2.0, 3.0),
        "nan_moment": ratio(10.0, 4.0, math.nan, 2.0, 3.0),
        "infinite_moment": ratio(10.0, 4.0, math.inf, 2.0, 3.0),
        "nan_denominator_mean": ratio(10.0, math.nan, 25.0, 2.0, 3.0),
        "huge_moments": ratio(1e200, 1e-150, 1e300, 1e-300, 0.0),
        "tiny_denominator": ratio(1e-300, 1e-300, 1e-300, 1e-300, 0.0),
        "large_offsets": ratio(1e15 + 1.0, 1e15, 4.0, 1.0, 1.0),
    }
    out = {name: described(build) for name, build in cases.items()}
    out["solved"] = three(cases["typical"], lift=0.05, n=20_000)
    out["keywords"] = described(
        lambda: Baseline.from_ratio(
            mean_num=10.0, mean_den=4.0, var_num=25.0, var_den=2.0, cov_num_den=3.0
        )
    )
    return out


# --------------------------------------------------------------------------------------
# Power and MDE curves
# --------------------------------------------------------------------------------------


@call(
    "curve.grid_order", "power_curve: product order, duplicates and scalars; one of lift or target"
)
def _() -> Any:
    baseline = mean_baseline()
    return {
        "product_order": curve_rows(
            n_per_arm=[20_000, 5_000], relative_lift=[0.05, 0.01], baseline=baseline
        ),
        "duplicates": curve_rows(
            n_per_arm=[5_000, 5_000], relative_lift=[0.02, 0.02], baseline=baseline
        ),
        "scalars": curve_rows(n_per_arm=5_000, relative_lift=0.02, baseline=baseline),
        "tuple_and_array": curve_rows(
            n_per_arm=(5_000, 10_000), relative_lift=np.array([0.02, 0.05]), baseline=baseline
        ),
        "array_sizes": curve_rows(
            n_per_arm=np.array([5_000, 10_000]), relative_lift=0.02, baseline=baseline
        ),
        "mde_scalars": curve_rows(n_per_arm=5_000, target_power=0.9, baseline=baseline),
        "mde_grid": curve_rows(
            n_per_arm=[5_000, 20_000], target_power=[0.9, 0.5, 0.9], baseline=baseline
        ),
        "both": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], target_power=[0.8], baseline=baseline
        ),
        "neither": curve_rows(n_per_arm=[5_000], baseline=baseline),
        "negative_and_zero_lift": curve_rows(
            n_per_arm=[5_000], relative_lift=[-0.02, 0.0], baseline=baseline
        ),
    }


@call(
    "curve.arguments", "power_curve: empty, nested and non-numeric grids; sizes that are not counts"
)
def _() -> Any:
    baseline = mean_baseline()
    lift = {"relative_lift": [0.02], "baseline": baseline}
    return {
        "empty_sizes": curve_rows(n_per_arm=[], **lift),
        "empty_lifts": curve_rows(n_per_arm=[5_000], relative_lift=[], baseline=baseline),
        "empty_targets": curve_rows(n_per_arm=[5_000], target_power=[], baseline=baseline),
        "text_sizes": curve_rows(n_per_arm="5000", **lift),
        "nested_sizes": curve_rows(n_per_arm=np.array([[5_000, 10_000]]), **lift),
        "float_size": curve_rows(n_per_arm=[5_000.0], **lift),
        "bool_size": curve_rows(n_per_arm=[True], **lift),
        "size_below_two": curve_rows(n_per_arm=[5_000, 1], **lift),
        "numpy_integer_sizes": curve_rows(n_per_arm=[np.int64(5_000)], **lift),
        "set_of_lifts": curve_rows(n_per_arm=[5_000], relative_lift={0.02}, baseline=baseline),
        "text_lift": curve_rows(n_per_arm=[5_000], relative_lift="0.02", baseline=baseline),
        "lift_at_floor": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02, -1.0], baseline=baseline
        ),
        "nan_lift": curve_rows(n_per_arm=[5_000], relative_lift=[math.nan], baseline=baseline),
        "target_out_of_range": curve_rows(
            n_per_arm=[5_000], target_power=[0.8, 1.0], baseline=baseline
        ),
        "target_at_null_power": curve_rows(
            n_per_arm=[5_000], target_power=[0.8, 0.05], baseline=baseline
        ),
        "no_baseline": attempt(lambda: power_curve(n_per_arm=[5_000], relative_lift=[0.02])),  # type: ignore[call-arg]
        "baseline_mapping": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline={"mean": 20.0, "var": 400.0}
        ),
    }


@call("curve.procedures", "power_curve: one procedure, several, and CUPED credit per procedure")
def _() -> Any:
    baseline = mean_baseline(cuped_rho=0.6)
    unadjusted = STD("mean")
    adjusted = procedure_with(decision_method={"name": "cuped", "variance_reduction": "cuped"})
    strict = STD("mean", alpha=0.01)
    one_sided = STD("mean", alternative="greater")
    return {
        "omitted": curve_rows(n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline),
        "single": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, procedure=strict
        ),
        "several": curve_rows(
            n_per_arm=[5_000, 10_000],
            relative_lift=[0.02],
            baseline=mean_baseline(),
            procedure=[unadjusted, strict, one_sided],
        ),
        "mixed_cuped_power": curve_rows(
            n_per_arm=[5_000],
            relative_lift=[0.02],
            baseline=baseline,
            procedure=[unadjusted, adjusted],
        ),
        "mixed_cuped_mde": curve_rows(
            n_per_arm=[5_000],
            target_power=[0.8],
            baseline=baseline,
            procedure=[adjusted, unadjusted],
        ),
        "empty_procedures": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, procedure=[]
        ),
        "not_a_procedure": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, procedure=["mean"]
        ),
        "text_procedure": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, procedure="mean"
        ),
        "design": curve_rows(
            n_per_arm=[5_000],
            relative_lift=[0.02],
            baseline=baseline,
            design=PowerDesign(power=0.9, allocation=0.25),
        ),
        "design_power_replaced_by_target": curve_rows(
            n_per_arm=[5_000],
            target_power=[0.5],
            baseline=baseline,
            design=PowerDesign(power=0.9, allocation=0.25),
        ),
        "design_mapping": curve_rows(
            n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, design={"power": 0.9}
        ),
    }


@call("curve.units_per_week", "power_curve: duration in days from units per week; values refused")
def _() -> Any:
    baseline = mean_baseline()
    out: dict[str, Any] = {}
    for rate in (None, 50_000, 50_000.0, 1, 0.5, 1e-300, 1e300, 0, -1.0, math.inf, math.nan,
                 True, "50000", np.int64(50_000), np.float64(50_000.0), Decimal(50_000)):  # fmt: skip
        out[f"units_per_week={rate!r}"] = curve_rows(
            n_per_arm=[5_000, 5_001], relative_lift=[0.02], baseline=baseline, units_per_week=rate
        )
    out["unequal_allocation"] = curve_rows(
        n_per_arm=[5_000],
        relative_lift=[0.02],
        baseline=baseline,
        design=PowerDesign(allocation=0.2),
        units_per_week=7_000,
    )
    return out


@call(
    "curve.sequential",
    "power_curve: a sequential procedure's expected size and duration, and workers",
)
def _() -> Any:
    baseline = mean_baseline()
    grid = {
        "n_per_arm": [2_000, 5_000, 8_000, 12_000],
        "relative_lift": [0.05],
        "baseline": baseline,
        "procedure": sequential(),
        "planned_looks": 3,
        "units_per_week": 1_000,
    }
    serial = curve_rows(**grid, max_workers=1)
    out: dict[str, Any] = {"serial": serial}
    for workers in (None, 2, 8):
        out[f"max_workers={workers!r}:same_rows"] = (
            curve_rows(**grid, max_workers=workers) == serial
        )
    for workers in (0, -1, True, 2.0, "2"):
        out[f"max_workers={workers!r}"] = curve_rows(**grid, max_workers=workers)
    out["fixed_ignores_workers"] = curve_rows(
        n_per_arm=[5_000], relative_lift=[0.02], baseline=baseline, max_workers=3
    )
    out["mde"] = curve_rows(
        n_per_arm=[5_000],
        target_power=[0.8],
        baseline=baseline,
        procedure=sequential(),
        planned_looks=3,
        units_per_week=1_000,
    )
    out["mixed_fixed_and_sequential"] = curve_rows(
        n_per_arm=[5_000],
        relative_lift=[0.05],
        baseline=baseline,
        procedure=[STD("mean"), sequential()],
        planned_looks=3,
    )
    out["invalid_looks_before_the_grid"] = curve_rows(
        n_per_arm=[5_000], relative_lift=[0.05], baseline=baseline, planned_looks=0
    )
    out["too_many_looks"] = curve_rows(
        n_per_arm=[5_000],
        relative_lift=[0.05],
        baseline=baseline,
        procedure=sequential(),
        planned_looks=257,
    )
    return out


def _schema(frame: Any) -> dict[str, str]:
    if isinstance(frame, pa.Table):
        return {field.name: str(field.type) for field in frame.schema}
    if isinstance(frame, pd.DataFrame):
        return {name: str(dtype) for name, dtype in frame.dtypes.items()}
    return {name: str(dtype) for name, dtype in frame.schema.items()}


@call(
    "frames.curve_backends",
    "PowerCurve.to_frame: polars, pandas, pyarrow; columns, types and nulls",
)
def _() -> Any:
    def curves() -> dict[str, Any]:
        return {
            "power": power_curve(
                n_per_arm=[50, 5_000],
                relative_lift=[4.0],
                baseline=Baseline(mean=1.0, var=100.0),
                units_per_week=700,
            ),
            "mde": power_curve(
                n_per_arm=[5_000], target_power=[0.8, 0.9], baseline=mean_baseline(trigger_rate=0.3)
            ),
            "clustered": power_curve(
                n_per_arm=[5_000],
                relative_lift=[0.05],
                baseline=mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0),
            ),
            "sequential": power_curve(
                n_per_arm=[5_000],
                relative_lift=[0.05],
                baseline=mean_baseline(),
                procedure=sequential(),
                planned_looks=3,
                units_per_week=1_000,
            ),
            "enumerated": power_curve(
                n_per_arm=[200], relative_lift=[0.5], baseline=Baseline.from_proportion(0.10)
            ),
            "empty_slice": power_curve(
                n_per_arm=[5_000], relative_lift=[0.05], baseline=mean_baseline()
            )[:0],
        }

    out: dict[str, Any] = {}
    built = curves()
    for backend in (None, "polars", "pandas", "pyarrow", "numpy"):
        for name, curve in built.items():

            def framed(curve: Any = curve, backend: Any = backend) -> dict[str, Any]:
                frame = curve.to_frame() if backend is None else curve.to_frame(backend=backend)
                return {"class": type(frame).__name__, "schema": _schema(frame), "frame": frame}

            out[f"{backend}:{name}"] = attempt(framed)
    out["positional_backend"] = attempt(lambda: type(built["power"].to_frame("pandas")).__name__)
    out["to_dicts"] = attempt(lambda: built["power"].to_dicts())
    return out


@call("frames.curve_list", "PowerCurve: a list of points; slices and sums keep the class")
def _() -> Any:
    curve = power_curve(
        n_per_arm=[5_000, 10_000, 20_000], relative_lift=[0.02], baseline=mean_baseline()
    )
    grown = curve[:1]
    grown += curve[1:2]
    return {
        "class": type(curve).__name__,
        "is_list": isinstance(curve, list),
        "length": len(curve),
        "first": curve[0],
        "last_class": type(curve[-1]).__name__,
        "slice_class": type(curve[1:]).__name__,
        "slice_sizes": [point.n_per_arm for point in curve[1:]],
        "sum_class": type(curve[:1] + curve[2:]).__name__,
        "sum_with_list_class": type(curve + list(curve)).__name__,
        "grown_class": type(grown).__name__,
        "grown_frame": grown.to_frame(backend="polars"),
        "constructed": PowerCurve(list(curve)[::-1]).to_dicts(),
        "point_dump": curve[0].model_dump(),
        "point_saved": curve[0].model_dump_json(),
        "point_frozen": attempt(lambda: setattr(curve[0], "power", 1.0)),
    }


# --------------------------------------------------------------------------------------
# Answers with a number missing, and the one planning warning
# --------------------------------------------------------------------------------------


def every_solver(
    baseline: Any, procedure: Any = None, design: Any = None, *, lift: Any, n: Any
) -> dict[str, Any]:
    """The three solvers and both kinds of curve row on one plan."""
    target = attempt(lambda: PowerDesign.model_validate(_v(design) or {}).power)

    def curve(**solve: Any) -> Any:
        return attempt(
            lambda: power_curve(
                n_per_arm=[n],
                baseline=_v(baseline),
                procedure=_v(procedure),
                design=_v(design),
                **solve,
            ).to_dicts()
        )

    return {
        **three(baseline, procedure, design, lift=lift, n=n),
        "curve_power": curve(relative_lift=[lift]),
        "curve_mde": curve(target_power=[float(str(target).removeprefix("float:"))])
        if isinstance(target, str)
        else target,
    }


@call(
    "unavailable.at_or_below_null_power",
    "MDE missing: the target is at or below the null's own power",
)
def _() -> Any:
    return {
        "two_sided_below_alpha": every_solver(
            mean_baseline, design=lambda: PowerDesign(power=0.04), lift=0.02, n=1_000
        ),
        "one_sided_at_alpha": every_solver(
            mean_baseline,
            lambda: STD(alternative="greater"),
            lambda: PowerDesign(power=0.05),
            lift=0.02,
            n=1_000,
        ),
        "just_above_alpha": every_solver(
            mean_baseline, design=lambda: PowerDesign(power=0.0500001), lift=0.02, n=1_000
        ),
        "clustered_t_reference": every_solver(
            lambda: mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0),
            design=lambda: PowerDesign(power=0.05),
            lift=0.05,
            n=5_000,
        ),
    }


@call("unavailable.unattainable", "MDE missing: no admissible effect reaches the target")
def _() -> Any:
    less = lambda: STD(alternative="less")  # noqa: E731
    return {
        "decreasing_noncentrality_peak": every_solver(mean_baseline, less, lift=-0.5, n=5),
        "decreasing_relative_lift_floor": every_solver(
            lambda: mean_baseline(compliance=0.1), less, lift=-0.5, n=200
        ),
        "increasing_bounded_rate_ceiling": every_solver(
            lambda: Baseline.from_proportion(0.9, cuped_rho=0.3), lift=0.05, n=20
        ),
        "decreasing_bounded": every_solver(
            lambda: Baseline.from_proportion(0.9, cuped_rho=0.3),
            lambda: STD("conversion", alternative="less"),
            lift=-0.05,
            n=5,
        ),
        "empty_admissible_direction": every_solver(
            lambda: mean_baseline(compliance=0.5),
            lambda: STD(alternative="less", null_lift=-0.6),
            lift=-0.7,
            n=5_000,
        ),
        "null_below_reachable_lifts_increasing": every_solver(
            lambda: mean_baseline(compliance=0.5),
            lambda: STD(null_lift=-0.6),
            lift=0.1,
            n=5_000,
        ),
        "enough_units_is_attainable": every_solver(mean_baseline, less, lift=-0.05, n=5_000),
    }


@call("unavailable.unrepresentable", "MDE missing: the answer has no float64 relative lift")
def _() -> Any:
    return {
        "increasing": every_solver(lambda: Baseline(mean=1.0, var=1e6), lift=1.0, n=2),
        "decreasing_from_a_huge_null": every_solver(
            lambda: Baseline(mean=1.0, var=1e3),
            lambda: STD(null_lift=1e17, alternative="less"),
            lambda: PowerDesign(power=0.5),
            lift=1e16,
            n=2,
        ),
        "increasing_from_a_huge_null": every_solver(
            lambda: Baseline(mean=1.0, var=1e3),
            lambda: STD(null_lift=1e17),
            lift=1e18,
            n=2,
        ),
        "null_overflows_under_compliance": every_solver(
            lambda: Baseline(mean=1.0, var=1.0, compliance=1e-9),
            lambda: STD(null_lift=1e300),
            lift=1e301,
            n=1_000,
        ),
        "null_overflows_under_compliance_less": every_solver(
            lambda: Baseline(mean=1.0, var=1.0, compliance=1e-9),
            lambda: STD(null_lift=1e300, alternative="less"),
            lift=1e299,
            n=1_000,
        ),
    }


@call(
    "unavailable.numerical_resolution",
    "MDE missing: the null's own replayed lift reaches the target",
)
def _() -> Any:
    tiny = lambda c: lambda: Baseline(mean=1.0, var=1e-30, compliance=c)  # noqa: E731
    return {
        "null_replay": every_solver(tiny(0.3), lambda: STD(null_lift=0.7), lift=0.8, n=10**6),
        "null_replay_greater": every_solver(
            tiny(0.6), lambda: STD(null_lift=0.7, alternative="greater"), lift=0.8, n=10**6
        ),
        "other_side_resolves": every_solver(
            tiny(0.3), lambda: STD(null_lift=0.7, alternative="less"), lift=0.6, n=10**6
        ),
        "coarse_null_spacing_exceeds_target": every_solver(
            tiny(0.3), lambda: STD(null_lift=0.2), lift=0.3, n=10**6
        ),
        "full_compliance_resolves": every_solver(
            lambda: Baseline(mean=1.0, var=1e-30), lambda: STD(null_lift=0.7), lift=0.8, n=10**6
        ),
    }


@call(
    "unavailable.delta_method_unreliable",
    "MDE missing: every reaching effect fails the log-scale guard",
)
def _() -> Any:
    noisy = lambda: Baseline(mean=1.0, var=100.0)  # noqa: E731
    return {
        "control_alone_fails": every_solver(noisy, lift=4.0, n=50),
        "decreasing": every_solver(noisy, lambda: STD(alternative="less"), lift=-0.9, n=600),
        "just_admitted": every_solver(noisy, lift=4.0, n=417),
        "guard_moves_the_mde_up": {f"n={n}": mde(n, noisy) for n in (201, 250, 400, 1_000)},
        # The guard applies to no clustered, encouragement, absorbed or sequential plan.
        "clustered_has_no_guard": every_solver(
            lambda: Baseline(mean=1.0, var=100.0, cluster_icc=0.05, avg_cluster_size=5.0),
            lift=4.0,
            n=50,
        ),
        "encouragement_has_no_guard": every_solver(
            lambda: Baseline(mean=1.0, var=100.0, compliance=0.9), lift=4.0, n=50
        ),
        "absorbed_has_no_guard": every_solver(
            lambda: Baseline(mean=1.0, var=100.0, icc=0.1), lift=4.0, n=50
        ),
        "triggered_keeps_the_guard": every_solver(
            lambda: Baseline(mean=1.0, var=100.0, trigger_rate=0.5), lift=4.0, n=100
        ),
        "sequential_has_no_guard": {
            "power": power(50, 4.0, noisy, sequential, planned_looks=2),
            "mde": mde(50, noisy, sequential, planned_looks=2),
        },
    }


@call("unavailable.sequential_companion", "a sequential answer whose companion MDE is missing")
def _() -> Any:
    return {
        "at_or_below_null_power": {
            "power": power(
                5_000,
                0.05,
                mean_baseline,
                sequential,
                lambda: PowerDesign(power=0.01),
                planned_looks=3,
            ),
            "mde": mde(
                5_000, mean_baseline, sequential, lambda: PowerDesign(power=0.01), planned_looks=3
            ),
        },
        "unattainable_decrease": {
            "power": power(
                4, -0.5, mean_baseline, lambda: sequential(alternative="less"), planned_looks=2
            ),
            "mde": mde(4, mean_baseline, lambda: sequential(alternative="less"), planned_looks=2),
        },
    }


def coarse_baseline(values: Any, quantile: float = 0.5) -> Any:
    """A quantile baseline over literal control values, through the public pilot route."""
    values = list(values)
    frame = pd.DataFrame({"unit": range(len(values)), "group": "control", "v": values})
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="group",
        control="control",
        metrics=[{"name": "v", "type": "quantile", "quantile": quantile}],
    )
    return planning_baseline(experiment, reader, "v")


@call(
    "unavailable.quantile",
    "quantile plans: the guard warning, a power ceiling, and grids too coarse",
)
def _() -> Any:
    heavy = lambda: planning_baseline(  # noqa: E731
        *latency_experiment("control", heavy_pilot()), "latency"
    )
    # Whole-number recordings: the interval never narrows below one recording step.
    rounded = lambda: coarse_baseline(  # noqa: E731
        np.round(np.random.default_rng(5).lognormal(3.0, 0.3, 400))
    )
    # A median of 1 whose next recorded value is 3.
    coarse = lambda: coarse_baseline([1.0] * 140 + [3.0] * 60)  # noqa: E731
    continuous = lambda: coarse_baseline(  # noqa: E731
        np.random.default_rng(5).lognormal(3.0, 0.3, 400)
    )
    return {
        "guard_sets_the_size": coded_warnings(lambda: required_sample_size(5.0, heavy())),
        "power_sets_the_size": coded_warnings(lambda: required_sample_size(1.0, heavy())),
        "recording_grid_ceiling": {
            "size": size(0.01, rounded),
            "size_lower_target": size(0.01, rounded, design=lambda: PowerDesign(power=0.10)),
            "power": power(5_000, 0.01, rounded),
            "mde": mde(5_000, rounded),
            "baseline": attempt(lambda: rounded().model_dump(exclude={"pilot_values"})),
        },
        "grid_as_coarse_as_the_quantile": {
            "size": size(10.0, coarse),
            "power": power(500, 10.0, coarse),
            "mde": mde(500, coarse),
        },
        "continuous_small_lift": {
            "size": size(0.01, continuous),
            "beyond_the_size_limit": size(1e-7, continuous),
        },
        "non_positive_values": {
            "baseline": attempt(
                lambda: coarse_baseline([-1.0, 0.0, 0.0, 1.0] * 50).model_dump(
                    exclude={"pilot_values"}
                )
            ),
            "zero_median": attempt(lambda: coarse_baseline([0.0] * 150 + [1.0, 2.0] * 25)),
        },
        "constant_values": attempt(lambda: coarse_baseline([5.0] * 100)),
    }


# --------------------------------------------------------------------------------------
# Refusals: declarations
# --------------------------------------------------------------------------------------

CUPED_METHOD = {"name": "cuped", "variance_reduction": "cuped"}


def cluster_baseline(**fields: Any) -> Any:
    return mean_baseline(cluster_icc=0.05, avg_cluster_size=50.0, **fields)


@call(
    "refusals.unsupported_combinations",
    "plans the solvers refuse: each unsupported pairing of options",
)
def _() -> Any:
    solve = {"lift": 0.05, "n": 5_000}
    return {
        "cluster_sequential": three(
            cluster_baseline, lambda: sequential(clustered=True), planned_looks=3, **solve
        ),
        "cluster_cuped": three(lambda: cluster_baseline(cuped_rho=0.5), **solve),
        "cluster_prior": three(
            cluster_baseline,
            lambda: procedure_with(STD(clustered=True), prior_present=True),
            **solve,
        ),
        "cluster_quantile": three(
            lambda: latency_baseline().model_copy(update={"avg_cluster_size": 5.0}),
            lambda: STD("quantile", clustered=True),
            lift=0.1,
            n=500,
        ),
        "cluster_quantile_default_procedure": three(
            lambda: latency_baseline().model_copy(update={"avg_cluster_size": 5.0}),
            lift=0.1,
            n=500,
        ),
        "sequential_trigger": three(
            lambda: mean_baseline(trigger_rate=0.5), sequential, planned_looks=3, **solve
        ),
        "sequential_prior": three(
            mean_baseline,
            lambda: procedure_with(sequential(), prior_present=True),
            planned_looks=3,
            **solve,
        ),
        "sequential_quantile": three(
            latency_baseline, lambda: sequential("quantile"), planned_looks=3, lift=0.1, n=500
        ),
        "sequential_secondary_two_arms": attempt(
            lambda: sequential(role="secondary", secondaries=2, comparisons=2)
        ),
        "quantile_one_sided": three(
            latency_baseline, lambda: STD("quantile", alternative="greater"), lift=0.1, n=500
        ),
        "quantile_shifted_null": three(
            latency_baseline, lambda: STD("quantile", null_lift=0.03), lift=0.1, n=500
        ),
        "quantile_guardrail": three(
            latency_baseline,
            lambda: STD("quantile", role="guardrail", preferred_direction="decrease"),
            lift=-0.1,
            n=500,
        ),
        "quantile_cuped_procedure": three(
            latency_baseline,
            lambda: procedure_with(STD("quantile"), decision_method=CUPED_METHOD),
            lift=0.1,
            n=500,
        ),
        "quantile_cuped_baseline": attempt(
            lambda: latency_baseline().model_copy(update={"cuped_rho": 0.5}).model_dump_json()
        ),
        "quantile_cuped_baseline_validated": attempt(
            lambda: QuantileBaseline.model_validate(
                {**latency_baseline().model_dump(), "cuped_rho": 0.5}
            )
        ),
        "quantile_secondary_is_planned": three(
            latency_baseline,
            lambda: STD("quantile", role="secondary", secondaries=2),
            lift=0.1,
            n=500,
        ),
        "quantile_triggered_is_planned": three(
            lambda: latency_baseline().model_copy(update={"trigger_rate": 0.5}), lift=0.1, n=500
        ),
    }


@call("refusals.cuped_methods", "CUPED credit follows the decision method; cuped_linear is refused")
def _() -> Any:
    credited = lambda: mean_baseline(cuped_rho=0.6)  # noqa: E731
    multicovariate = lambda: MethodSpec(  # noqa: E731
        name="cuped_multicovariate",
        variance_reduction="cuped_multicovariate",
        covariates=(
            CupedCovariate(name="pre_revenue", kind="continuous"),
            CupedCovariate(name="pre_visits", kind="continuous"),
        ),
    )
    return {
        "derived_from_baseline": three(credited),
        "decision_method_cuped": three(
            credited, lambda: procedure_with(decision_method=CUPED_METHOD)
        ),
        "decision_method_cuped_without_rho": three(
            mean_baseline, lambda: procedure_with(decision_method=CUPED_METHOD)
        ),
        "sensitivity_only_earns_no_credit": three(
            credited, lambda: procedure_with(sensitivity_methods=(CUPED_METHOD,))
        ),
        "unadjusted_baseline": three(mean_baseline),
        "cuped_linear_decision": three(
            credited, lambda: procedure_with(decision_method=multicovariate())
        ),
        "cuped_linear_sensitivity": three(
            credited, lambda: procedure_with(sensitivity_methods=(multicovariate(),))
        ),
        "cuped_linear_curve": curve_rows(
            n_per_arm=[5_000],
            relative_lift=[0.02],
            baseline=mean_baseline(),
            procedure=procedure_with(decision_method=multicovariate()),
        ),
        "sequential_scalar_cuped": {
            "power": power(5_000, 0.05, credited, sequential, planned_looks=3),
            "mde": mde(5_000, credited, sequential, planned_looks=3),
        },
        "rate_metric_keeps_the_closed_form": three(
            lambda: Baseline.from_proportion(0.10, cuped_rho=0.5), lift=0.10, n=15_000
        ),
    }


@call(
    "refusals.winsorization",
    "percentile winsorization: planned two-sided only, refused before any solve",
)
def _() -> Any:
    def winsorized(kind: str, base: Any = None, **parts: Any) -> Callable[[], Any]:
        return lambda: procedure_with(base and base(), metric={"winsorization": kind}, **parts)

    greater = lambda: STD(alternative="greater")  # noqa: E731
    out: dict[str, Any] = {
        "none": three(mean_baseline),
        "fixed": three(mean_baseline, winsorized("fixed")),
        "fixed_one_sided": three(mean_baseline, winsorized("fixed", greater)),
        "percentile_two_sided": three(mean_baseline, winsorized("percentile")),
        "percentile_greater": three(mean_baseline, winsorized("percentile", greater)),
        "percentile_less": three(
            mean_baseline, winsorized("percentile", lambda: STD(alternative="less")), lift=-0.02
        ),
        "percentile_cuped": three(
            lambda: mean_baseline(cuped_rho=0.5),
            winsorized("percentile", decision_method=CUPED_METHOD),
        ),
        "percentile_cuped_from_baseline": three(
            lambda: mean_baseline(cuped_rho=0.5), winsorized("percentile")
        ),
        "percentile_absorbed": three(lambda: mean_baseline(icc=0.2), winsorized("percentile")),
        "percentile_encouragement": three(
            lambda: mean_baseline(compliance=0.5), winsorized("percentile")
        ),
        "percentile_triggered": three(
            lambda: mean_baseline(trigger_rate=0.5), winsorized("percentile")
        ),
        "percentile_clustered": three(
            cluster_baseline, winsorized("percentile", lambda: STD(clustered=True)), lift=0.05
        ),
        "percentile_sequential": three(
            mean_baseline, winsorized("percentile", sequential), planned_looks=3, n=5_000
        ),
        "percentile_prior": three(mean_baseline, winsorized("percentile", prior_present=True)),
        "percentile_segmented": three(
            mean_baseline,
            winsorized("percentile", analysis={"view": "breakout", "segmented": True}),
        ),
        "percentile_curve": curve_rows(
            n_per_arm=[5_000],
            relative_lift=[0.02],
            baseline=mean_baseline(),
            procedure=winsorized("percentile", greater)(),
        ),
        "percentile_rate_keeps_the_log_ratio_model": {
            "power": power(
                200, 0.5, sparse_rate, winsorized("percentile", lambda: STD("conversion"))
            )
        },
        "unknown": attempt(winsorized("iqr")),
    }
    return out


@call(
    "refusals.procedure_fields",
    "the full constructor: families, priors, axes and inference it rejects",
)
def _() -> Any:
    def family(kind: str, axes: Any, size: int, alpha: float = 0.05) -> Callable[[], Any]:
        return lambda: procedure_with(
            decision={"family": {"kind": kind, "axes": axes, "nominal_alpha": alpha}},
            family_expansion={"family_size": size},
        )

    def axes(**fields: Any) -> Callable[[], Any]:
        return lambda: procedure_with(analysis=fields)

    plain = three(mean_baseline)
    return {
        "segmented_family": three(
            mean_baseline,
            lambda: procedure_with(
                analysis={"view": "breakout", "segmented": True},
                decision={
                    "family": {
                        "kind": "bonferroni",
                        "axes": ("arm", "segment"),
                        "nominal_alpha": 0.05,
                    }
                },
                family_expansion={"family_size": 6},
            ),
        ),
        "segmented_family_alone:alpha=0.05/6": three(mean_baseline, lambda: STD(alpha=0.05 / 6)),
        "metric_family": three(mean_baseline, family("bonferroni", ("metric",), 4)),
        "family_bh": attempt(family("bh", ("metric",), 4)),
        "family_e_bh": attempt(family("e_bh", ("metric",), 4)),
        "uncorrected_with_family_size": attempt(family("none", (), 2)),
        "uncorrected_with_axes": attempt(family("none", ("arm",), 1)),
        "corrected_without_axes": attempt(family("bonferroni", (), 2)),
        "unknown_axis": attempt(family("bonferroni", ("region",), 2)),
        "duplicate_axes": attempt(family("bonferroni", ("arm", "arm"), 2)),
        "axes_out_of_order": attempt(family("bonferroni", ("segment", "arm"), 2)),
        "family_size_zero": attempt(family("bonferroni", ("arm",), 0)),
        "prior_mean_is_planned": three(mean_baseline, lambda: procedure_with(prior_present=True))
        == plain,
        "prior_rate_keeps_the_log_ratio_model": three(
            sparse_rate,
            lambda: procedure_with(STD("conversion"), prior_present=True),
            lift=0.5,
            n=200,
        ),
        "prior_rate_finite_sample": three(
            sparse_rate,
            lambda: procedure_with(
                STD("conversion", conversion_inference="finite_sample"), prior_present=True
            ),
            lift=0.5,
            n=200,
        ),
        "observational_is_planned": three(mean_baseline, axes(identification="observational"))
        == plain,
        "observational_with_compliance": three(
            lambda: mean_baseline(compliance=0.5), axes(identification="observational")
        ),
        "encouragement_declared": three(
            lambda: mean_baseline(compliance=0.5), axes(identification="encouragement")
        )
        == three(lambda: mean_baseline(compliance=0.5)),
        "encouragement_at_full_compliance_drops_the_guard": mde(
            50, lambda: Baseline(mean=1.0, var=100.0), axes(identification="encouragement")
        ),
        "absorption_declared_drops_the_guard": mde(
            50, lambda: Baseline(mean=1.0, var=100.0), axes(variance_adjustment="factor_absorption")
        ),
        "triggered_declared_at_full_rate": three(mean_baseline, axes(population="triggered"))
        == plain,
        "views_do_not_move_the_answer": {
            view: three(mean_baseline, axes(view=view)) == plain
            for view in ("breakout", "daily", "asof")
        },
        "open_windows_do_not_move_the_answer": three(
            mean_baseline, axes(completed_windows_only=False)
        )
        == plain,
        "estimand_is_free_text": three(mean_baseline, lambda: procedure_with(estimand="median"))
        == plain,
        "signed_ratio": attempt(lambda: procedure_with(decision={"signed_ratio": True})),
        "absolute_decision": three(
            mean_baseline,
            lambda: ArmPlanningProcedure(
                **{
                    **STD().model_dump(),
                    "decision": {
                        "scale": "absolute",
                        "alternative": "two-sided",
                        "null_abs": 0.0,
                        "family": {"kind": "none", "axes": (), "nominal_alpha": 0.05},
                    },
                }
            ),
        ),
        "unknown_field": attempt(lambda: procedure_with(power=0.9)),
        "cluster_dependence_with_text": attempt(lambda: procedure_with(dependence="clustered")),
        "revalidated_on_use": power(
            5_000,
            0.02,
            mean_baseline,
            lambda: STD().model_copy(update={"dependence": "household"}),
        ),
        "constructor_classes": attempt(
            lambda: (
                ArmPlanningProcedure(
                    assignment=ParallelAssignment(),
                    analysis=AnalysisAxes(
                        identification="randomized",
                        view="total",
                        segmented=False,
                        completed_windows_only=True,
                        population="assigned",
                        variance_adjustment="none",
                    ),
                    dependence="iid",
                    inference=FixedInference(),
                    estimand="mean",
                    metric=MetricCapabilities(
                        metric_type="mean",
                        value_scale="relative",
                        winsorization="none",
                        outcome_window="bounded",
                        uptake_window="not_applicable",
                    ),
                    decision=RelativeDecisionPolicy(
                        alternative="two-sided",
                        null_lift=0.0,
                        family=FamilyPolicy(kind="none", axes=(), nominal_alpha=0.05),
                    ),
                    family_expansion=PlanningFamilyExpansion(family_size=1),
                    decision_method=MethodSpec(name="unadjusted"),
                    sensitivity_methods=(),
                    prior_present=False,
                )
                == STD("mean")
            )
        ),
        "standard_dump": attempt(lambda: STD("mean").model_dump()),
        "standard_saved": attempt(lambda: STD("mean").model_dump_json()),
        "secondary_dump": attempt(lambda: STD(role="secondary", secondaries=3).model_dump()),
        "sequential_dump": attempt(lambda: sequential().model_dump()),
    }


@call(
    "refusals.wrong_types",
    "arguments of the wrong type: which are coded refusals and which are not",
)
def _() -> Any:
    baseline = mean_baseline()
    return {
        "baseline_mapping": three({"mean": 20.0, "var": 400.0}),
        "baseline_mapping_with_procedure": three({"mean": 20.0, "var": 400.0}, lambda: STD()),
        "baseline_none": three(None),
        "baseline_number": three(20.0, lambda: STD()),
        "baseline_summary_stats": three(lambda: SummaryStats(n=50, mean=20.0, var=400.0), STD),
        "procedure_text": three(baseline, "mean"),
        "procedure_mapping": three(baseline, lambda: STD().model_dump()),
        "procedure_design_swapped": three(baseline, PowerDesign(), STD()),
        "design_procedure": three(baseline, design=STD()),
        "lift_text": three(baseline, lift="0.02"),
        "size_text": three(baseline, n="25000"),
        "lift_list": three(baseline, lift=[0.02]),
        "size_list": three(baseline, n=[25_000]),
        "baseline_text_fields": described(lambda: Baseline(mean="20", var="400")),
        "baseline_decimal_fields": described(
            lambda: Baseline(mean=Decimal("20"), var=Decimal("400"))
        ),
        "baseline_fraction_fields": described(
            lambda: Baseline(mean=Fraction(20), var=Fraction(400))
        ),
        "baseline_integer_fields": described(lambda: Baseline(mean=20, var=400)),
        "baseline_bool_fields": described(lambda: Baseline(mean=True, var=True)),
        "baseline_numpy_fields": described(
            lambda: Baseline(mean=np.float32(20.0), var=np.int64(400))
        ),
        "baseline_positional": attempt(lambda: Baseline(20.0, 400.0)),  # type: ignore[misc]
    }


# --------------------------------------------------------------------------------------
# Baselines read from data: one pilot through every public way data comes in
# --------------------------------------------------------------------------------------

EXPOSED_AT = dt.datetime(2025, 1, 10, 9)
PRE_PERIOD_AT = dt.datetime(2025, 1, 5, 9)  # inside the seven-day pre-period
OUTCOME_AT = dt.datetime(2025, 1, 10, 15)  # inside the one-day metric window
PADDING_AT = dt.datetime(2025, 1, 19, 9)  # after the window, so no window is still open
SNAPSHOT_AT = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)


def pilot_units(*, clustered: bool = False, n_per_arm: int = 60) -> list[dict[str, Any]]:
    """The pilot's truth, one record per unit: outcomes, a pre-period covariate, a store.

    A third of the units never purchase. When ``clustered`` each store sits in one arm,
    carries a store effect, and two stores per arm never see the triggering event.
    """
    units = []
    for arm, prefix in (("control", "c"), ("treatment", "t")):
        for i in range(n_per_arm):
            store_effect = 3.0 * (i % 13) if clustered else 0.0
            units.append(
                {
                    "user_id": f"{prefix}{i:03d}",
                    "variant": arm,
                    "store": f"{prefix}{i % 13:02d}" if clustered else f"s{i % 3}",
                    "pre_revenue": 2.0 + i % 5 + i % 2,
                    "revenue": None
                    if i % 3 == 0
                    else 5.0 + (arm == "treatment") + i % 5 + store_effect,
                    "converted": int(i % 3 != 0),
                    "sessions": 1 + i % 2,
                    "latency": round(20 + 3 * (i % 11) + 0.25 * (i % 7), 2),
                    "viewed": i % 5 != 0 and (not clustered or i % 13 < 11),
                }
            )
    return units


def event_rows(units: list[dict[str, Any]], *, trigger: bool = False) -> list[dict[str, Any]]:
    """The warehouse's event table for ``units``; ``trigger`` adds the triggering events."""
    rows: list[dict[str, Any]] = []

    def add(unit: Mapping[str, Any], at: dt.datetime, event: str, **values: Any) -> None:
        rows.append(
            {
                "user_id": unit["user_id"],
                "event_at": at,
                "event": event,
                "group_id": None,
                "experiment_id": None,
                "store_id": unit["store"],
                "revenue": None,
                "sess": None,
                "latency": None,
                **values,
            }
        )

    for unit in units:
        add(unit, EXPOSED_AT, "exposure", group_id=unit["variant"], experiment_id="exp")
        if trigger and unit["viewed"]:
            add(unit, EXPOSED_AT + dt.timedelta(hours=1), "viewed")
        add(unit, PRE_PERIOD_AT, "purchase", revenue=unit["pre_revenue"])
        if unit["revenue"] is not None:
            add(unit, OUTCOME_AT, "purchase", revenue=unit["revenue"])
        for visit in range(unit["sessions"]):
            add(unit, OUTCOME_AT + dt.timedelta(minutes=5 * visit), "session_end", sess=1)
        add(unit, OUTCOME_AT, "load", latency=unit["latency"])
        add(unit, PADDING_AT, "purchase", revenue=0.0)
        add(unit, PADDING_AT, "session_end", sess=0)
        add(unit, PADDING_AT, "load", latency=0.0)
    return rows


def definitions(*, clustered: bool = False, trigger: bool = False) -> dict[str, Any]:
    """The warehouse declaration of the pilot: five metrics over one event table."""
    secondaries: list[Any] = ["revenue", "purchase_rate", "rps", "latency_p50"]
    if not clustered:
        secondaries.append({"metric": "revenue_cuped", "decision_method": CUPED_METHOD})
    experiment: dict[str, Any] = {
        "name": "exp",
        "exposure": "assignment",
        "unit": "user_id",
        "start": "2025-01-10",
        "end": "2025-01-20",
        "control_group": "control",
        "n_pre_periods": 7,
        "plan": {"secondaries": secondaries},
    }
    if clustered:
        experiment["cluster"] = "store"
    if trigger:
        experiment["trigger"] = "viewed"
    window = {"window_days": 1}
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "viewed", "column": None},
                    {"name": "purchase", "column": "revenue"},
                    {"name": "session_end", "column": "sess"},
                    {"name": "load", "column": "latency"},
                ],
                "properties": [
                    {"name": "store", "column": "store_id", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": [
            {"name": "assignment", "fact": "exposure"},
            {"name": "viewed", "fact": "viewed"},
        ],
        "metrics": [
            {"type": "mean", "name": "revenue", "entity": "user_id", "fact": "purchase",
             "aggregation": "sum", **window},
            {"type": "conversion", "name": "purchase_rate", "entity": "user_id",
             "fact": "purchase", **window},
            {"type": "ratio", "name": "rps", "entity": "user_id",
             "numerator": {"fact": "purchase", "aggregation": "sum", **window},
             "denominator": {"fact": "session_end", "aggregation": "count", **window}},
            {"type": "mean", "name": "revenue_cuped", "entity": "user_id", "fact": "purchase",
             "aggregation": "sum", **window},
            {"type": "quantile", "name": "latency_p50", "quantile": 0.5, "entity": "user_id",
             "fact": "load", "aggregation": "sum"},
        ],
        "experiments": [experiment],
    }  # fmt: skip


PILOT_METRICS = ("revenue", "purchase_rate", "rps", "revenue_cuped", "latency_p50")
MOMENT_METRICS = PILOT_METRICS[:4]


def frame_metrics(names: tuple[str, ...] = PILOT_METRICS) -> list[Any]:
    """The same five metrics declared over the unit frame's columns."""
    declared = {
        "revenue": MetricSpec(name="revenue", type="mean", missing="zero"),
        "purchase_rate": MetricSpec(
            name="purchase_rate", type="conversion", value_column="converted"
        ),
        "rps": MetricSpec(
            name="rps", type="ratio", numerator="revenue", denominator="sessions", missing="zero"
        ),
        "revenue_cuped": MetricSpec(
            name="revenue_cuped",
            type="mean",
            value_column="revenue",
            missing="zero",
            decision_method=Method.cuped(
                covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
            ),
        ),
        "latency_p50": MetricSpec(
            name="latency_p50", type="quantile", quantile=0.5, value_column="latency"
        ),
    }
    return [declared[name] for name in names]


SUMMARY_COLUMNS = (
    "user_id", "variant", "store", "revenue", "converted", "sessions", "pre_revenue", "latency"
)  # fmt: skip


def summary_frame(units: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per unit: the dataframe form of the same pilot."""
    return pd.DataFrame([{name: unit[name] for name in SUMMARY_COLUMNS} for unit in units])


def panel_frame(units: list[dict[str, Any]]) -> pd.DataFrame:
    """Two rows per unit: a day with nothing, then the day carrying the unit's totals."""
    rows = []
    for unit in units:
        fixed = {name: unit[name] for name in ("user_id", "variant", "store", "pre_revenue")}
        rows.append(
            {**fixed, "date": dt.date(2025, 1, 10), "revenue": 0.0, "converted": 0,
             "sessions": 0, "latency": 0.0}
        )  # fmt: skip
        rows.append(
            {**fixed, "date": dt.date(2025, 1, 11), "revenue": unit["revenue"] or 0.0,
             "converted": unit["converted"], "sessions": unit["sessions"],
             "latency": unit["latency"]}
        )  # fmt: skip
    return pd.DataFrame(rows)


def summary_pilot(frame: Any, names: tuple[str, ...] = PILOT_METRICS, **binding: Any) -> Any:
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=frame_metrics(names),
        **binding,
    )


def panel_pilot(frame: Any, names: tuple[str, ...] = PILOT_METRICS, **binding: Any) -> Any:
    return from_frame(
        frame,
        shape="panel",
        unit="user_id",
        group="variant",
        date="date",
        control="control",
        metrics=frame_metrics(names),
        **binding,
    )


def connection(rows: list[dict[str, Any]]) -> Any:
    """An in-memory DuckDB database holding ``rows`` as the ``events`` table.

    One thread: a parallel aggregate adds floats in an order that varies from run to run,
    which moves a pilot's moments in their last place.
    """
    con = ibis.duckdb.connect()
    con.raw_sql("SET threads TO 1")
    table = pa.Table.from_pylist(rows)
    for index, field in enumerate(table.schema):
        if pa.types.is_null(field.type):
            table = table.set_column(index, field.name, table.column(index).cast(pa.float64()))
    con.create_table("events", obj=table)
    return con


@contextmanager
def warehouse(declared: Mapping[str, Any], rows: list[dict[str, Any]]) -> Iterator[tuple[Any, Any]]:
    """``(pilot, connection)``: the declared experiment bound to an in-memory database."""
    with tempfile.TemporaryDirectory() as folder:
        con = connection(rows)
        path = Path(folder) / "definitions.yaml"
        path.write_text(yaml.safe_dump(dict(declared)), encoding="utf-8")
        try:
            pilot = from_definitions(
                path,
                con,
                experiment_name="exp",
                source_snapshot_evidence=SourceSnapshotEvidence(
                    SNAPSHOT_AT, {"events": SNAPSHOT_AT}
                ),
            )
            try:
                yield pilot, con
            finally:
                pilot[1].close()
        finally:
            con.disconnect()


@contextmanager
def pilot_warehouse(*, clustered: bool = False, trigger: bool = False) -> Iterator[tuple[Any, Any]]:
    units = pilot_units(clustered=clustered)
    with warehouse(
        definitions(clustered=clustered, trigger=trigger), event_rows(units, trigger=trigger)
    ) as bound:
        yield bound


def adopted(pilot: Any, con: Any, *, without: tuple[str, ...] = ()) -> Any:
    """Publish the pilot's unit-day artifact with every extension it offers, then adopt it."""
    context = artifact_context(*pilot)
    extensions = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind not in without
    ]
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    reference = publish_unit_day_artifact(*pilot, store, extensions=extensions)
    return from_unit_day_artifact(store, reference, expected_context=context)


def replayed(pilot: Any, names: tuple[str, ...] = MOMENT_METRICS, **binding: Any) -> Any:
    """Export the pilot's moments to a file and read them back through ``from_moments``."""
    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder) / "moments.parquet"
        export_moments(*pilot, destination)
        rows = pq.read_table(destination).to_pylist()
    return from_moments(rows, metrics=frame_metrics(names), **{"control": "control", **binding})


def pilot_baselines(pilot: Any, names: tuple[str, ...] = PILOT_METRICS) -> dict[str, Any]:
    return {name: described(lambda name=name: planning_baseline(*pilot, name)) for name in names}


@call(
    "ingress.unit_summary",
    "planning_baseline from a unit summary frame; each baseline then planned",
)
def _() -> Any:
    pilot = summary_pilot(summary_frame(pilot_units()))
    out = pilot_baselines(pilot)
    # The rate metric's own plan replays the count decision; that is the conversion unit's.
    for name in ("revenue", "rps", "revenue_cuped", "latency_p50"):
        out[f"{name}:planned"] = {
            "power": power(400, 0.25, lambda name=name: planning_baseline(*pilot, name)),
            "mde": mde(400, lambda name=name: planning_baseline(*pilot, name)),
        }
    out["unknown_metric"] = attempt(lambda: planning_baseline(*pilot, "margin"))
    out["metric_not_text"] = attempt(lambda: planning_baseline(*pilot, 0))  # type: ignore[arg-type]
    out["experiment_only"] = attempt(lambda: planning_baseline(pilot[0], None, "revenue"))  # type: ignore[arg-type]
    return out


@call("ingress.unit_summary_libraries", "the same unit summary as pandas, polars and pyarrow")
def _() -> Any:
    frame = summary_frame(pilot_units())
    libraries = {
        "pandas": lambda: frame,
        "polars": lambda: pl.from_pandas(frame),
        "pyarrow": lambda: pa.Table.from_pandas(frame, preserve_index=False),
        "polars_lazy": lambda: pl.from_pandas(frame).lazy(),
        "records": lambda: frame.to_dict("records"),
    }
    return {
        name: attempt(lambda build=build: pilot_baselines(summary_pilot(build())))
        for name, build in libraries.items()
    }


@call("ingress.unit_panel", "planning_baseline from a per-day unit panel of the same pilot")
def _() -> Any:
    frame = panel_frame(pilot_units())
    out = attempt(lambda: pilot_baselines(panel_pilot(frame)))
    out["polars"] = attempt(lambda: pilot_baselines(panel_pilot(pl.from_pandas(frame))))
    out["pyarrow"] = attempt(
        lambda: pilot_baselines(panel_pilot(pa.Table.from_pandas(frame, preserve_index=False)))
    )
    return out


@call("ingress.moments", "planning_baseline from exported moments; quantiles have no moments")
def _() -> Any:
    units = pilot_units()
    exported = summary_pilot(summary_frame(units), MOMENT_METRICS)
    out = attempt(lambda: pilot_baselines(replayed(exported), MOMENT_METRICS))
    out["quantile_over_a_scalar_cube"] = attempt(
        lambda: planning_baseline(
            *from_moments(
                _moment_rows(exported),
                metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
                control="control",
            ),
            "revenue",
        )
    )
    out["quantile_not_exported"] = attempt(
        lambda: from_moments(
            _moment_rows(exported), metrics=frame_metrics(PILOT_METRICS), control="control"
        )
    )
    out["quantile_export"] = attempt(lambda: _moment_rows(summary_pilot(summary_frame(units))))
    return out


def _moment_rows(pilot: Any) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder) / "moments.parquet"
        export_moments(*pilot, destination)
        return pq.read_table(destination).to_pylist()


@call("ingress.definitions", "planning_baseline from warehouse definitions on in-memory DuckDB")
def _() -> Any:
    with pilot_warehouse() as (pilot, _con):
        return pilot_baselines(pilot)


@call(
    "ingress.unit_day_artifact", "planning_baseline from a published and adopted unit-day artifact"
)
def _() -> Any:
    with pilot_warehouse() as (pilot, con):
        out = attempt(lambda: pilot_baselines(adopted(pilot, con)))
        out["without_cuped_preperiod"] = attempt(
            lambda: pilot_baselines(
                adopted(pilot, con, without=("cuped_preperiod",)), ("revenue", "revenue_cuped")
            )
        )
        return out


CLUSTER_METRICS = ("revenue", "purchase_rate", "rps", "latency_p50")
CLUSTER_FRAME_METRICS = CLUSTER_METRICS[:3]  # a clustered frame refuses a quantile metric


@call(
    "ingress.cluster",
    "a declared cluster: unit summary, definitions, artifact; panel and moments refuse",
)
def _() -> Any:
    units = pilot_units(clustered=True)
    frame = summary_frame(units)
    out: dict[str, Any] = {
        "unit_summary": attempt(
            lambda: pilot_baselines(
                summary_pilot(frame, CLUSTER_FRAME_METRICS, cluster="store"),
                CLUSTER_FRAME_METRICS,
            )
        ),
        "unit_summary_unclustered": attempt(
            lambda: pilot_baselines(summary_pilot(frame, CLUSTER_METRICS), CLUSTER_METRICS)
        ),
        "unit_summary_quantile": attempt(
            lambda: pilot_baselines(
                summary_pilot(frame, ("latency_p50",), cluster="store"), ("latency_p50",)
            )
        ),
        "unit_summary_cuped": attempt(
            lambda: pilot_baselines(
                summary_pilot(frame, ("revenue_cuped",), cluster="store"), ("revenue_cuped",)
            )
        ),
        "unit_panel": attempt(
            lambda: pilot_baselines(
                panel_pilot(panel_frame(units), CLUSTER_FRAME_METRICS, cluster="store"),
                CLUSTER_FRAME_METRICS,
            )
        ),
        "moments": attempt(
            lambda: pilot_baselines(
                replayed(summary_pilot(frame, MOMENT_METRICS[:3], cluster="store")),
                MOMENT_METRICS[:3],
            )
        ),
        "planned": three(
            lambda: planning_baseline(
                *summary_pilot(frame, CLUSTER_FRAME_METRICS, cluster="store"), "revenue"
            ),
            lift=0.25,
            n=400,
        ),
    }
    with pilot_warehouse(clustered=True) as (pilot, con):
        out["definitions"] = attempt(lambda: pilot_baselines(pilot, CLUSTER_METRICS))
        out["unit_day_artifact"] = attempt(
            lambda: pilot_baselines(adopted(pilot, con), CLUSTER_METRICS)
        )
        out["unit_day_artifact_without_cluster_identity"] = attempt(
            lambda: pilot_baselines(
                adopted(pilot, con, without=("cluster_identity",)), ("revenue",)
            )
        )
    return out


@call("ingress.trigger", "a declared trigger: the triggered population and its share of control")
def _() -> Any:
    out: dict[str, Any] = {}
    with pilot_warehouse(trigger=True) as (pilot, con):
        out["definitions"] = attempt(lambda: pilot_baselines(pilot))
        out["unit_day_artifact"] = attempt(lambda: pilot_baselines(adopted(pilot, con)))
        for missing in (
            ("trigger_population",),
            ("assignment_counts",),
            ("trigger_measure_stats",),
            ("trigger_population", "assignment_counts", "trigger_measure_stats"),
        ):
            out[f"artifact_without:{'+'.join(missing)}"] = attempt(
                lambda missing=missing: pilot_baselines(
                    adopted(pilot, con, without=missing), ("revenue", "latency_p50")
                )
            )
        out["planned"] = three(lambda: planning_baseline(*pilot, "revenue"), lift=0.25, n=400)
    # A frame carries no experiment declaration: the assigned population is planned.
    out["unit_summary_plans_assigned"] = attempt(
        lambda: pilot_baselines(summary_pilot(summary_frame(pilot_units())), ("revenue",))
    )
    return out


@call(
    "ingress.trigger_and_cluster",
    "a declared trigger and cluster: participation and assigned cluster size",
)
def _() -> Any:
    out: dict[str, Any] = {}
    with pilot_warehouse(clustered=True, trigger=True) as (pilot, con):
        out["definitions"] = attempt(lambda: pilot_baselines(pilot, CLUSTER_METRICS))
        out["unit_day_artifact"] = attempt(
            lambda: pilot_baselines(adopted(pilot, con), CLUSTER_METRICS)
        )
        out["artifact_without_assignment_counts"] = attempt(
            lambda: pilot_baselines(
                adopted(pilot, con, without=("assignment_counts",)), ("revenue",)
            )
        )
        out["planned"] = three(lambda: planning_baseline(*pilot, "revenue"), lift=0.5, n=600)
    return out


def encouragement_units(arms: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """Forty units per arm; in each treatment arm the first ``arms[arm]`` units take up."""
    takers = {"treatment": 20} if arms is None else dict(arms)
    units = []
    for arm in ("control", *takers):
        for i in range(40):
            clicked = i < takers.get(arm, 0)
            units.append(
                {
                    "user_id": f"{arm[0]}{arm[-1]}{i:02d}",
                    "group": arm,
                    "clicked": int(clicked),
                    "revenue": 10.0 + i % 7 + (4.0 if clicked else 0.0),
                }
            )
    return units


def encouragement_design(arms: tuple[str, ...] = ("treatment",)) -> Any:
    share = 1.0 / (1 + len(arms))
    return Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment moves revenue only via uptake"
        ),
        one_sided=True,
        allocation={"control": share, **dict.fromkeys(arms, share)},
    )


def encouragement_pilot(units: list[dict[str, Any]], *, shape: str = "summary") -> Any:
    arms = tuple(dict.fromkeys(u["group"] for u in units if u["group"] != "control"))
    frame = pd.DataFrame(units)
    options: dict[str, Any] = {}
    if shape == "panel":
        frame["day"] = dt.date(2025, 1, 10)
        options["date"] = "day"
    return from_frame(
        frame,
        shape=shape,
        unit="user_id",
        group="group",
        metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
        design=encouragement_design(arms),
        uptake="clicked",
        plan=AnalysisPlan(secondaries=["revenue"]),
        **options,
    )


def encouragement_definitions() -> dict[str, Any]:
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "clicked", "column": None},
                    {"name": "purchase", "column": "revenue"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "mean",
                "name": "revenue",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 1,
                "preferred_direction": "increase",
            }
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": "2025-01-20",
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": {"secondaries": ["revenue"]},
                "design": {
                    "mechanism": "encouragement",
                    "uptake": {"fact": "clicked"},
                    "one_sided": True,
                    "exclusion_restriction": {
                        "justification": "assignment moves revenue only via uptake"
                    },
                },
            }
        ],
    }


def encouragement_events(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for unit in units:
        base = {
            "user_id": unit["user_id"],
            "group_id": None,
            "experiment_id": None,
            "revenue": None,
        }
        rows.append(
            {**base, "event_at": EXPOSED_AT, "event": "exposure", "group_id": unit["group"],
             "experiment_id": "exp"}
        )  # fmt: skip
        if unit["clicked"]:
            rows.append(
                {**base, "event_at": EXPOSED_AT + dt.timedelta(hours=1), "event": "clicked"}
            )
        rows.append(
            {**base, "event_at": OUTCOME_AT, "event": "purchase", "revenue": unit["revenue"]}
        )
        rows.append({**base, "event_at": PADDING_AT, "event": "purchase", "revenue": 0.0})
    return rows


@call(
    "ingress.encouragement", "an encouragement pilot: compliance from the uptake contrast, per path"
)
def _() -> Any:
    units = encouragement_units()
    names = ("revenue",)
    out: dict[str, Any] = {
        "unit_summary": attempt(lambda: pilot_baselines(encouragement_pilot(units), names)),
        "unit_panel": attempt(
            lambda: pilot_baselines(encouragement_pilot(units, shape="panel"), names)
        ),
        "moments": attempt(
            lambda: pilot_baselines(
                from_moments(
                    _moment_rows(encouragement_pilot(units)),
                    metrics=[
                        MetricSpec(name="revenue", type="mean", preferred_direction="increase")
                    ],
                    design=encouragement_design(),
                    plan=AnalysisPlan(secondaries=["revenue"]),
                ),
                names,
            )
        ),
        "planned": three(
            lambda: planning_baseline(*encouragement_pilot(units), "revenue"), lift=0.25, n=400
        ),
        "two_arms_same_uptake": attempt(
            lambda: pilot_baselines(
                encouragement_pilot(encouragement_units({"treatment": 20, "variant_b": 20})), names
            )
        ),
        "two_arms_different_uptake": attempt(
            lambda: pilot_baselines(
                encouragement_pilot(encouragement_units({"treatment": 20, "variant_b": 10})), names
            )
        ),
        "full_uptake": attempt(
            lambda: pilot_baselines(
                encouragement_pilot(encouragement_units({"treatment": 40})), names
            )
        ),
        "no_uptake": attempt(
            lambda: pilot_baselines(
                encouragement_pilot(encouragement_units({"treatment": 0})), names
            )
        ),
    }
    with warehouse(encouragement_definitions(), encouragement_events(units)) as (pilot, con):
        out["definitions"] = attempt(lambda: pilot_baselines(pilot, names))
        out["unit_day_artifact"] = attempt(lambda: pilot_baselines(adopted(pilot, con), names))
    return out


def switchback_rows() -> list[dict[str, Any]]:
    """Six units over four two-period cycles, each cycle in a fixed mix of CT and TC orders."""
    rows = []
    for unit in range(6):
        for cycle in range(4):
            order = ("control", "treatment") if (unit + 2 * cycle) % 3 else ("treatment", "control")
            for period, arm in enumerate(order):
                level = 10.0 + unit + 0.5 * cycle + 0.25 * period + (unit * 7 + cycle * 3) % 5 * 0.4
                rows.append(
                    {
                        "unit": f"u{unit}",
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "group": arm,
                        "orders": level + (2.0 if arm == "treatment" else 0.0),
                    }
                )
    return rows


@call("ingress.switchback", "a switchback pilot: its own baseline for a mean, a quantile refused")
def _() -> Any:
    roles = {"unit": "unit", "cycle": "cycle", "period": "period", "step": "step", "group": "group"}
    half = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )

    def pilot(metrics: Any) -> Any:
        return from_switchback_frame(
            pl.DataFrame(switchback_rows()),
            **roles,
            metrics=metrics,
            identification=half,
            assignment=assignment,
        )

    def mean_baseline_and_size() -> dict[str, Any]:
        experiment, reader = pilot({"orders": "mean"})
        with reader:
            baseline = planning_baseline(experiment, reader, "orders")
            return {
                "class": type(baseline).__name__,
                "baseline": baseline,
                "units_needed": attempt(lambda: switchback_required_blocks_or_units(1.0, baseline)),
                "arm_solver": attempt(lambda: required_sample_size(0.1, baseline)),
            }

    return {
        "mean": attempt(mean_baseline_and_size),
        "quantile": attempt(
            lambda: pilot([MetricSpec(name="orders", type="quantile", quantile=0.5)])
        ),
        "cluster_argument": attempt(
            lambda: from_switchback_frame(
                pl.DataFrame(switchback_rows()),
                **roles,
                metrics={"orders": "mean"},
                identification=half,
                assignment=assignment,
                cluster="unit",
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Missing data and numeric edges of a pilot
# --------------------------------------------------------------------------------------


def simple_pilot(
    values: Any, *, covariate: Any = None, denominator: Any = None, **binding: Any
) -> Any:
    """Alternating control and treatment units over literal outcome values."""
    values = list(values)
    data: dict[str, Any] = {
        "unit": [f"u{i:04d}" for i in range(len(values))],
        "arm": ["control", "treatment"] * (len(values) // 2) + ["control"] * (len(values) % 2),
        "y": values,
    }
    metric: dict[str, Any] = {"name": "y", "type": "mean"}
    if covariate is not None:
        data["x"] = list(covariate)
        metric["decision_method"] = Method.cuped(covariates="x")
    if denominator is not None:
        data["d"] = list(denominator)
        metric = {**metric, "type": "ratio", "numerator": "y", "denominator": "d"}
    binding = {"metrics": [metric], **binding}
    return from_frame(
        pd.DataFrame(data), shape="summary", unit="unit", group="arm", control="control", **binding
    )


def seeded_values(n: int = 200, seed: int = 17) -> np.ndarray:
    return np.round(np.random.default_rng(seed).gamma(2.0, 5.0, n), 3)


def read_y(pilot: Callable[[], Any]) -> Any:
    return described(lambda: planning_baseline(*pilot(), "y"))


@call(
    "edges.pilot_no_variance", "pilots with nothing to plan from: constant outcomes and covariates"
)
def _() -> Any:
    values = seeded_values()
    return {
        "constant_outcome": read_y(lambda: simple_pilot([5.0] * 200)),
        "constant_control_only": read_y(
            lambda: simple_pilot([5.0 if i % 2 == 0 else v for i, v in enumerate(values)])
        ),
        "all_convert": read_y(
            lambda: simple_pilot([1] * 200, metrics=[{"name": "y", "type": "conversion"}])
        ),
        "none_convert": read_y(
            lambda: simple_pilot([0] * 200, metrics=[{"name": "y", "type": "conversion"}])
        ),
        "zero_mean_outcome": read_y(lambda: simple_pilot([-1.0, 0.0, 1.0, 0.0] * 50)),
        "negative_mean_outcome": read_y(lambda: simple_pilot(-values)),
        "proportional_ratio": read_y(lambda: simple_pilot(2.0 * values, denominator=values)),
        "constant_ratio_denominator": read_y(lambda: simple_pilot(values, denominator=[1.0] * 200)),
        "constant_covariate": read_y(lambda: simple_pilot(values, covariate=[3.0] * 200)),
        "covariate_repeats_outcome": read_y(lambda: simple_pilot(values, covariate=values)),
        "covariate_is_scaled_outcome": read_y(
            lambda: simple_pilot(values, covariate=2.0 * values + 1.0)
        ),
        "uncorrelated_covariate": read_y(
            lambda: simple_pilot(values, covariate=seeded_values(seed=99))
        ),
        "one_control_unit": read_y(lambda: simple_pilot(values[:3])),
        "two_control_units": read_y(lambda: simple_pilot(values[:4])),
        "no_control_arm": attempt(
            lambda: planning_baseline(
                *from_frame(
                    pd.DataFrame({"unit": ["a", "b"], "arm": ["treatment"] * 2, "y": [1.0, 2.0]}),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    control="control",
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            )
        ),
        "control_only_pilot": attempt(
            lambda: planning_baseline(
                *from_frame(
                    pd.DataFrame({"unit": range(100), "arm": "control", "y": seeded_values(100)}),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    control="control",
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            ).model_dump()
        ),
        "quantile_one_control_value": attempt(lambda: coarse_baseline([5.0])),
        "quantile_few_control_values": attempt(lambda: coarse_baseline([5.0, 6.0, 7.0])),
        "single_cluster": read_y(
            lambda: simple_pilot(values, metrics=[{"name": "y", "type": "mean"}], cluster="arm")
        ),
        "one_unit_per_cluster": read_y(
            lambda: simple_pilot(values, metrics=[{"name": "y", "type": "mean"}], cluster="unit")
        ),
    }


@call(
    "edges.pilot_numbers", "pilot values: integers past 2**53, decimals, offsets and near overflow"
)
def _() -> Any:
    values = seeded_values()
    big = [2**53 + 1 + (i * 37) % 11 for i in range(200)]
    return {
        "reference": read_y(lambda: simple_pilot(values)),
        "integers": read_y(lambda: simple_pilot([int(v) + 1 for v in values])),
        "neighbouring_integers_above_2**53": read_y(lambda: simple_pilot(big)),
        "the_same_as_floats": read_y(lambda: simple_pilot([float(v) for v in big])),
        "decimals": read_y(lambda: simple_pilot([Decimal(str(v)) for v in values])),
        "polars_decimals": attempt(
            lambda: planning_baseline(
                *from_frame(
                    pl.DataFrame(
                        {
                            "unit": [f"u{i:04d}" for i in range(200)],
                            "arm": ["control", "treatment"] * 100,
                            "y": [Decimal(str(v)) for v in values],
                        }
                    ),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    control="control",
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            ).model_dump()
        ),
        "float32": read_y(lambda: simple_pilot(values.astype(np.float32))),
        "large_offset": read_y(lambda: simple_pilot(values + 1e9)),
        "larger_offset": read_y(lambda: simple_pilot(values + 1e15)),
        "tiny_scale": read_y(lambda: simple_pilot(values * 1e-150)),
        "tinier_scale": read_y(lambda: simple_pilot(values * 1e-200)),
        "huge_scale": read_y(lambda: simple_pilot(values * 1e150)),
        "huger_scale": read_y(lambda: simple_pilot(values * 1e200)),
        "infinite_value": read_y(lambda: simple_pilot([math.inf, *values[1:]])),
        "ratio_large_offset": read_y(
            lambda: simple_pilot(values + 1e9, denominator=seeded_values(seed=5) + 1e9)
        ),
        "cuped_large_offset": read_y(
            lambda: simple_pilot(values + 1e9, covariate=0.5 * values + seeded_values(seed=5) + 1e9)
        ),
        "cuped_reference": read_y(
            lambda: simple_pilot(values, covariate=0.5 * values + seeded_values(seed=5))
        ),
    }


@call("edges.pilot_row_order", "the same pilot with its rows in another order")
def _() -> Any:
    units = pilot_units()
    frame = summary_frame(units)
    shuffled = frame.iloc[np.random.default_rng(23).permutation(len(frame))].reset_index(drop=True)
    orders = {
        "as_built": frame,
        "reversed": frame.iloc[::-1].reset_index(drop=True),
        "shuffled": shuffled,
        "sorted_by_outcome": frame.sort_values("latency", kind="stable").reset_index(drop=True),
    }
    out: dict[str, Any] = {
        name: pilot_baselines(summary_pilot(ordered)) for name, ordered in orders.items()
    }
    out["all_equal"] = all(out[name] == out["as_built"] for name in orders)
    out["clustered_shuffled"] = pilot_baselines(
        summary_pilot(
            summary_frame(pilot_units(clustered=True))
            .sample(frac=1.0, random_state=7)
            .reset_index(drop=True),
            CLUSTER_FRAME_METRICS,
            cluster="store",
        ),
        CLUSTER_FRAME_METRICS,
    )
    return out


@call("edges.pilot_missing_data", "missing outcomes, covariates, groups and units in a pilot")
def _() -> Any:
    values = [None if i % 10 == 0 else float(v) for i, v in enumerate(seeded_values())]
    covariate = [None if i % 7 == 0 else float(v) for i, v in enumerate(seeded_values(seed=5))]
    full = seeded_values()

    def declared(**metric: Any) -> list[dict[str, Any]]:
        return [{"name": "y", "type": "mean", **metric}]

    def with_column(column: str, entries: list[Any], **binding: Any) -> Callable[[], Any]:
        def build() -> Any:
            frame = pd.DataFrame(
                {
                    "unit": [f"u{i:04d}" for i in range(200)],
                    "arm": ["control", "treatment"] * 100,
                    "y": full,
                }
            )
            frame[column] = entries
            return from_frame(
                frame,
                shape="summary",
                unit="unit",
                group="arm",
                control="control",
                metrics=declared(),
                **binding,
            )

        return build

    return {
        "outcome_default": read_y(lambda: simple_pilot(values)),
        "outcome_as_zero": read_y(lambda: simple_pilot(values, metrics=declared(missing="zero"))),
        "outcome_nan": read_y(lambda: simple_pilot([math.nan if v is None else v for v in values])),
        "all_control_outcomes_missing": read_y(
            lambda: simple_pilot([None if i % 2 == 0 else float(v) for i, v in enumerate(full)])
        ),
        "covariate_default": read_y(lambda: simple_pilot(full, covariate=covariate)),
        "covariate_as_zero": read_y(
            lambda: simple_pilot(
                full,
                covariate=covariate,
                metrics=declared(
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(name="x", kind="continuous", missing="zero")
                    )
                ),
            )
        ),
        "missing_group": read_y(
            with_column(
                "arm", [None if i == 4 else a for i, a in enumerate(["control", "treatment"] * 100)]
            )
        ),
        "missing_unit": read_y(
            with_column("unit", [None if i == 4 else f"u{i:04d}" for i in range(200)])
        ),
        "duplicate_unit": read_y(
            with_column("unit", ["u0000" if i == 2 else f"u{i:04d}" for i in range(200)])
        ),
        "missing_outcome_column": attempt(
            lambda: planning_baseline(
                *simple_pilot(full, metrics=[{"name": "revenue", "type": "mean"}]), "revenue"
            )
        ),
        "text_outcome": read_y(lambda: simple_pilot([str(v) for v in full])),
        "empty_frame": read_y(lambda: simple_pilot([])),
    }


@call(
    "edges.solver_numbers",
    "solver inputs at the edges of float64; of the sizes at 2**53 only 2**53 + 1 keeps its label",
)
def _() -> Any:
    unit = lambda: Baseline(mean=1.0, var=1.0)  # noqa: E731
    out: dict[str, Any] = {}
    for lift in (1e-3, 1e-6, 1e-12, 1e-150, 1e-300, 5e-324, 1e300, 1.7e308):
        out[f"lift={lift!r}"] = {"size": size(lift, unit), "power": power(10**6, lift, unit)}
    out["lift_one_ulp_from_null"] = three(
        unit, lambda: STD(null_lift=0.5), lift=math.nextafter(0.5, 1.0), n=10**6
    )
    out["lifts_either_side_of_null"] = {
        "above": power(10**12, math.nextafter(0.5, 1.0), unit, lambda: STD(null_lift=0.5)),
        "below": power(10**12, math.nextafter(0.5, 0.0), unit, lambda: STD(null_lift=0.5)),
    }
    for n in (2**53 - 1, 2**53, 2**53 + 1, 2**63, 10**18, 10**300, 10**400):
        out[f"n={n:.3e}" if n < 10**300 else f"n=10**{len(str(n)) - 1}"] = {
            "power": power(n, 1e-9, unit),
            "mde": mde(n, unit),
        }
    out["tiny_variance_exact_lift"] = three(
        lambda: Baseline(mean=1.0, var=1e-300), lift=1e-9, n=1_000
    )
    out["huge_variance"] = three(lambda: Baseline(mean=1.0, var=1e300), lift=1e-9, n=1_000)
    out["huge_mean_and_variance"] = three(
        lambda: Baseline(mean=1e300, var=1e300), lift=0.05, n=20_000
    )
    out["tiny_mean_and_variance"] = three(
        lambda: Baseline(mean=1e-300, var=1e-300), lift=0.05, n=20_000
    )
    out["allocation_near_one:size"] = size(
        1e-6, unit, design=lambda: PowerDesign(allocation=1 - 1e-15)
    )
    out["allocation_near_zero:size"] = size(
        1e-6, unit, design=lambda: PowerDesign(allocation=1e-15)
    )
    out["allocation_near_zero:huge_n"] = power(
        10**300, 0.05, unit, design=lambda: PowerDesign(allocation=1e-15)
    )
    out["power_near_one"] = three(
        unit, design=lambda: PowerDesign(power=1 - 1e-15), lift=0.05, n=10**4
    )
    out["decrease_near_floor"] = three(unit, lift=-0.999999999, n=1_000)
    out["decrease_next_to_floor"] = three(unit, lift=math.nextafter(-1.0, 0.0), n=1_000)
    out["trigger_rate_and_compliance_tiny"] = three(
        lambda: Baseline(mean=1.0, var=1.0, trigger_rate=1e-6, compliance=1e-6),
        lift=0.5,
        n=10**9,
    )
    return out


# --------------------------------------------------------------------------------------
# State between calls: a baseline read, saved, restored and planned from
# --------------------------------------------------------------------------------------


def plan_steps(pilot: Any, name: str) -> dict[str, Any]:
    """One metric from pilot to plan; every step's output and what the next step is given."""
    steps: dict[str, Any] = {}
    baseline = planning_baseline(*pilot, name)
    steps["1_baseline"] = described(baseline)
    text = baseline.model_dump_json()
    restored = Baseline.model_validate_json(text)
    steps["2_restored"] = {
        "class": type(restored).__name__,
        "equal": restored == baseline,
        "saved_again_equal": restored.model_dump_json() == text,
    }
    sized = required_sample_size(0.25, restored)
    steps["3_sized"] = sized
    steps["4_power_at_size"] = power(sized.n_per_arm, 0.25, restored)
    steps["5_mde_at_size"] = mde(sized.n_per_arm, restored)
    steps["6_one_unit_fewer"] = power(sized.n_per_arm - 1, 0.25, restored)
    detectable = minimum_detectable_effect(sized.n_per_arm, restored).mde_relative
    steps["7_mde_carried"] = detectable
    steps["7_size_for_that_mde"] = size(detectable, restored)
    steps["8_curve_around_size"] = curve_rows(
        n_per_arm=[sized.n_per_arm - 1, sized.n_per_arm, 2 * sized.n_per_arm],
        relative_lift=[0.25],
        baseline=restored,
    )
    return steps


@call(
    "state.pilot_to_plan",
    "pilot, baseline, saved text, restored baseline, size, then power and MDE at that size",
)
def _() -> Any:
    pilot = summary_pilot(summary_frame(pilot_units()))
    return {
        name: attempt(lambda name=name: plan_steps(pilot, name))
        for name in ("revenue_cuped", "rps", "latency_p50")
    }


@call("state.saved_baselines", "each kind of baseline through its saved forms and back")
def _() -> Any:
    baselines: dict[str, Callable[[], Any]] = {
        "mean": mean_baseline,
        "ratio": ratio_baseline,
        "conversion": lambda: Baseline.from_proportion(0.10, cuped_rho=0.3),
        "retention": lambda: Baseline(mean=0.4, var=0.24, metric_type="retention"),
        "clustered_triggered": lambda: mean_baseline(
            cluster_icc=0.2, avg_cluster_size=10.0, trigger_rate=0.2, cluster_participation=0.5
        ),
        "quantile": latency_baseline,
    }

    def forms(build: Callable[[], Any]) -> dict[str, Any]:
        baseline = build()
        text = baseline.model_dump_json()
        python = baseline.model_dump()
        strings = {key: str(value) for key, value in python.items() if value is not None}
        strings.pop("pilot_values", None)
        return {
            "dump_keys": sorted(python),
            "saved": text if not isinstance(baseline, QuantileBaseline) else len(text),
            "json": type(Baseline.model_validate_json(text)).__name__,
            "json_equal": Baseline.model_validate_json(text) == baseline,
            "json_bytes_equal": Baseline.model_validate_json(text.encode()) == baseline,
            "python_equal": Baseline.model_validate(python) == baseline,
            "instance_equal": Baseline.model_validate(baseline) == baseline,
            "own_class_equal": type(baseline).model_validate_json(text) == baseline,
            "strings": attempt(lambda: Baseline.model_validate_strings(strings)),
            "copy_keeps_class": type(baseline.model_copy(update={"trigger_rate": 0.5})).__name__,
            "hashable": attempt(lambda: isinstance(hash(baseline), int)),
        }

    out = {name: attempt(lambda build=build: forms(build)) for name, build in baselines.items()}
    out["planned_before_and_after_equal"] = attempt(
        lambda: (lambda b: (required_sample_size(0.1, b), b)[1] == latency_baseline())(
            latency_baseline()
        )
    )
    control_values = latency_pilot()["latency"].to_numpy()[::2]
    out["quantile_from_control_values"] = {
        "declared_metric": attempt(
            lambda: (
                QuantileBaseline.from_control_values(
                    QuantileMetric(name="latency", quantile=0.5, entity="unit", fact="latency"),
                    control_values,
                )
                == latency_baseline()
            )
        ),
        "frame_metric": attempt(
            lambda: QuantileBaseline.from_control_values(
                MetricSpec(name="latency", type="quantile", quantile=0.5), control_values
            )
        ),
        "nested_values": attempt(
            lambda: QuantileBaseline.from_control_values(
                QuantileMetric(name="latency", quantile=0.5, entity="unit", fact="latency"),
                control_values.reshape(2, -1),
            )
        ),
        "non_finite_values": attempt(
            lambda: QuantileBaseline.from_control_values(
                QuantileMetric(name="latency", quantile=0.5, entity="unit", fact="latency"),
                [1.0, math.nan, 3.0],
            )
        ),
    }
    return out


@call("state.refused_restores", "saved baselines that were edited, truncated or mislabelled")
def _() -> Any:
    quantile = latency_baseline().model_dump()
    plain = mean_baseline().model_dump()

    def restore(payload: Any) -> Any:
        return described(lambda: Baseline.model_validate(payload))

    def edited(**changes: Any) -> dict[str, Any]:
        return {**quantile, **changes}

    return {
        "quantile_without_pilot_values": restore(
            {k: v for k, v in quantile.items() if k != "pilot_values"}
        ),
        "quantile_pilot_values_null": restore(edited(pilot_values=None)),
        "quantile_pilot_values_empty": restore(edited(pilot_values=[])),
        "quantile_one_pilot_value": restore(edited(pilot_values=[5.0])),
        "quantile_two_pilot_values": restore(edited(pilot_values=[5.0, 6.0])),
        "quantile_pilot_values_unsorted": attempt(
            lambda: list(Baseline.model_validate(edited(pilot_values=[9.0, 3.0, 6.0])).pilot_values)
        ),
        "quantile_pilot_value_nan": restore(edited(pilot_values=[5.0, math.nan, 6.0])),
        "quantile_pilot_value_infinite": restore(edited(pilot_values=[5.0, math.inf, 6.0])),
        "quantile_pilot_value_text": restore(edited(pilot_values=[5.0, "six"])),
        "quantile_level_out_of_range": restore(edited(quantile_q=1.0)),
        "quantile_level_changed_plans_differently": attempt(
            lambda: required_sample_size(0.1, Baseline.model_validate(edited(quantile_q=0.9)))
        ),
        "quantile_mean_edited_still_plans_from_values": attempt(
            lambda: (
                required_sample_size(0.1, Baseline.model_validate(edited(mean=1.0, var=1.0)))
                == required_sample_size(0.1, Baseline.model_validate(quantile))
            )
        ),
        "quantile_without_metric_name": restore(
            {k: v for k, v in quantile.items() if k != "metric_name"}
        ),
        "quantile_with_cuped_rho": restore(edited(cuped_rho=0.5)),
        "quantile_relabelled_mean": restore(edited(metric_type="mean")),
        "quantile_through_its_own_class_relabelled": described(
            lambda: QuantileBaseline.model_validate(edited(metric_type="mean"))
        ),
        "mean_relabelled_quantile": restore({**plain, "metric_type": "quantile"}),
        "mean_with_pilot_values_relabelled_quantile": restore(
            {**plain, "metric_type": "quantile", "pilot_values": [1.0, 2.0, 3.0]}
        ),
        "mean_with_unknown_field": restore({**plain, "sd": 20.0}),
        "mean_with_text_number": restore({**plain, "mean": "20.0"}),
        "mean_with_invalid_value": restore({**plain, "var": -1.0}),
        "mean_missing_field": restore({"mean": 20.0}),
        "malformed_json": attempt(lambda: Baseline.model_validate_json('{"mean": 20.0, "var"')),
        "json_list": attempt(lambda: Baseline.model_validate_json("[20.0, 400.0]")),
        "json_quantile_without_values": attempt(
            lambda: Baseline.model_validate_json(
                '{"mean": 5.0, "var": 2.0, "metric_type": "quantile"}'
            )
        ),
        "strings_quantile_without_values": attempt(
            lambda: Baseline.model_validate_strings(
                {"mean": "5.0", "var": "2.0", "metric_type": "quantile"}
            )
        ),
        "not_a_mapping": attempt(lambda: Baseline.model_validate(20.0)),
    }


@call(
    "state.sequential_declaration",
    "a sequential plan sized, declared, then evaluated at its own size",
)
def _() -> Any:
    baseline = mean_baseline()
    procedure = sequential()
    sized = required_sample_size(0.05, baseline, procedure, planned_looks=3)
    declared = sized.inference_to_declare
    return {
        "1_sized": sized,
        "2_declared": {"spec": declared, "saved": declared.model_dump_json()},
        "3_power_at_size": power(sized.n_per_arm, 0.05, baseline, procedure, planned_looks=3),
        "4_mde_at_size": mde(sized.n_per_arm, baseline, procedure, planned_looks=3),
        "5_one_unit_fewer": power(sized.n_per_arm - 1, 0.05, baseline, procedure, planned_looks=3),
        "6_declaration_is_not_a_planning_input": attempt(lambda: STD(inference=declared)),
        "7_other_look_count_at_that_size": power(
            sized.n_per_arm, 0.05, baseline, procedure, planned_looks=6
        ),
    }


@call("state.result_invariants", "what a saved PowerResult must satisfy to be read back")
def _() -> Any:
    valid = achieved_power(25_000, 0.02, mean_baseline()).model_dump()
    valid.pop("numerical_qualification")

    def result(**changes: Any) -> Any:
        return attempt(lambda: PowerResult(**{**valid, **changes}))

    return {
        "valid": result(),
        "with_computed_field": attempt(
            lambda: PowerResult.model_validate(
                achieved_power(25_000, 0.02, mean_baseline()).model_dump()
            )
        ),
        "power_above_one": result(power=1.5),
        "power_negative": result(power=-0.1),
        "power_nan": result(power=math.nan),
        "lower_without_upper": result(power_lower=0.1),
        "bounds_do_not_enclose": result(power_lower=0.9, power_upper=0.95),
        "bounds_enclose": result(power_lower=0.1, power_upper=0.9, power_basis="exact"),
        "lower_bound_without_bounds": result(power_basis="lower_bound"),
        "lower_bound_not_at_lower_end": result(
            power_basis="lower_bound", power_lower=0.1, power_upper=0.9
        ),
        "lower_bound": result(
            power_basis="lower_bound", power_lower=valid["power"], power_upper=0.9
        ),
        "unknown_basis": result(power_basis="simulated"),
        "mde_missing_without_reason": result(mde_relative=None),
        "mde_present_with_reason": result(mde_unavailable_reason="unattainable"),
        "mde_missing_with_reason": result(mde_relative=None, mde_unavailable_reason="unattainable"),
        "mde_unknown_reason": result(mde_relative=None, mde_unavailable_reason="too_small"),
        "mde_at_floor": result(mde_relative=-1.0),
        "mde_nan": result(mde_relative=math.nan),
        "effective_var_zero": result(effective_var=0.0),
        "effective_var_infinite": result(effective_var=math.inf),
        "qualification_follows_declared_inference": attempt(
            lambda: (
                PowerResult(
                    **{**valid, "inference_to_declare": InferenceSpec(kind="asymptotic_mean")}
                ).numerical_qualification
            )
        ),
        "qualification_of_enumerated": attempt(
            lambda: (
                PowerResult(
                    **{**valid, "power_basis": "exact", "power_lower": 0.1, "power_upper": 0.9}
                ).numerical_qualification
            )
        ),
        "frozen": attempt(lambda: setattr(PowerResult(**valid), "power", 0.5)),
    }


# --------------------------------------------------------------------------------------
# Combinations with other units: one call per documented combination
# --------------------------------------------------------------------------------------


@call("combination.conversion_counts", "rate metrics planned from the runtime's count decision")
def _() -> Any:
    def finite(**options: Any) -> Callable[[], Any]:
        return lambda: STD("conversion", conversion_inference="finite_sample", **options)

    return {
        "secondary_member": {
            "power": power(
                1_000, 0.5, sparse_rate, lambda: STD("conversion", role="secondary", secondaries=3)
            )
        },
        "triggered": {
            "power": power(
                1_000, 0.5, lambda: sparse_rate().model_copy(update={"trigger_rate": 0.5})
            )
        },
        "encouragement": {
            "power": power(1_000, 0.5, lambda: sparse_rate().model_copy(update={"compliance": 0.5}))
        },
        "one_sided": {
            "power": power(200, 0.5, sparse_rate, lambda: STD("conversion", alternative="greater"))
        },
        "shifted_null": {
            "power": power(200, 0.5, sparse_rate, lambda: STD("conversion", null_lift=0.1))
        },
        "unequal_allocation": {
            "power": power(200, 0.5, sparse_rate, design=lambda: PowerDesign(allocation=0.3))
        },
        "declared_variance_is_not_read": attempt(
            lambda: (
                achieved_power(
                    200, 0.5, Baseline(mean=0.10, var=0.5, metric_type="conversion")
                ).power
                == achieved_power(200, 0.5, sparse_rate()).power
            )
        ),
        "small_size": size(2.0, sparse_rate),
        "curve": curve_rows(n_per_arm=[100, 200], relative_lift=[0.5, 1.0], baseline=sparse_rate()),
        "mde_curve": curve_rows(n_per_arm=[300], target_power=[0.8, 0.5], baseline=sparse_rate()),
        "arm_above_ceiling": {
            "power": power(2 * 10**9, 0.5, sparse_rate, finite()),
            "mde": mde(2 * 10**9, sparse_rate, finite()),
        },
        "alpha_below_solver_floor": {
            "power": power(200, 0.5, sparse_rate, finite(alpha=1e-9)),
            "size": size(0.5, sparse_rate, finite(alpha=1e-9)),
        },
        "lopsided_allocation": size(
            0.5, sparse_rate, finite(), lambda: PowerDesign(allocation=1e-10)
        ),
        "rate_of_one_under_alternative": {
            "power": power(50, 1.0, lambda: Baseline.from_proportion(0.5))
        },
    }


@call(
    "combination.sequential_roles",
    "sequential plans by role, side, allocation and baseline adjustment",
)
def _() -> Any:
    def at(procedure: Any, baseline: Any = mean_baseline, design: Any = None, **solve: Any) -> Any:
        options = {"planned_looks": 3, **solve}
        return {
            "power": power(5_000, 0.05, baseline, procedure, design, **options),
            "mde": mde(5_000, baseline, procedure, design, **options),
        }

    return {
        "primary": at(sequential),
        "greater": at(lambda: sequential(alternative="greater")),
        "less_decrease": {
            "power": power(
                5_000, -0.05, mean_baseline, lambda: sequential(alternative="less"), planned_looks=3
            ),
            "mde": mde(
                5_000, mean_baseline, lambda: sequential(alternative="less"), planned_looks=3
            ),
        },
        "secondary": at(lambda: sequential(role="secondary", secondaries=3)),
        "guardrail": at(lambda: sequential(role="guardrail", preferred_direction="increase")),
        "two_arms": at(lambda: sequential(comparisons=2)),
        "shifted_null": at(lambda: sequential(null_lift=0.02)),
        "unequal_allocation": at(sequential, design=lambda: PowerDesign(allocation=0.3)),
        "compliance": at(sequential, lambda: mean_baseline(compliance=0.5)),
        "absorbed_factor": at(sequential, lambda: mean_baseline(icc=0.3)),
        "ratio": at(lambda: sequential("ratio"), ratio_baseline),
        "conversion": at(lambda: sequential("conversion"), lambda: Baseline.from_proportion(0.10)),
        "size_one_sided": size(
            0.05, mean_baseline, lambda: sequential(alternative="greater"), planned_looks=3
        ),
        "size_wrong_side": size(
            -0.05, mean_baseline, lambda: sequential(alternative="greater"), planned_looks=3
        ),
        "size_at_null": size(0.0, mean_baseline, sequential, planned_looks=3),
    }


@call("combination.segment_contrasts", "segment-pairwise solvers: one call each on a mean baseline")
def _() -> Any:
    baseline = mean_baseline()
    procedure = STD("mean")
    return {
        "size": attempt(
            lambda: segment_pairwise_required_sample_size(0.05, 0.10, 0.5, 0.5, baseline, procedure)
        ),
        "power": attempt(
            lambda: segment_pairwise_achieved_power(
                20_000, 0.05, 0.10, 0.5, 0.5, baseline, procedure
            )
        ),
        "mde": attempt(
            lambda: segment_pairwise_minimum_detectable_effect(
                20_000, 0.5, 0.5, baseline, procedure
            )
        ),
        "quantile_refused": attempt(
            lambda: segment_pairwise_achieved_power(
                500, 0.05, 0.10, 0.5, 0.5, latency_baseline(), STD("quantile")
            )
        ),
    }


@call(
    "combination.segment_heterogeneity", "Cochran's Q power: fixed deviations and a random spread"
)
def _() -> Any:
    theta, var = [0.00, 0.05, 0.10, 0.02, 0.08], [4e-4, 9e-4, 1e-3, 2.5e-3, 6e-4]
    fixed = joint_q_power_fixed(theta, var)
    return {
        "fixed": fixed,
        "fixed_alpha": {
            a: attempt(lambda a=a: joint_q_power_fixed(theta, var, a)) for a in (0.01, 0.10)
        },
        "two_segments": joint_q_power_fixed([0.0, 0.1], [1e-3, 2e-3]),
        "two_segments_closed_form_noncentrality": (0.1 - 0.0) ** 2 / (1e-3 + 2e-3),
        "common_shift_same": joint_q_power_fixed([t + 1.0 for t in theta], var),
        "reordered_same": joint_q_power_fixed(theta[::-1], var[::-1]) == fixed,
        "large_absolute_effects": joint_q_power_fixed(
            [1e16, 1e16 + 2.0, 1e16 + 4.0], [1.0, 2.0, 3.0]
        ),
        "the_same_contrasts_near_zero": joint_q_power_fixed([0.0, 2.0, 4.0], [1.0, 2.0, 3.0]),
        "noncentrality_beyond_float64": joint_q_power_fixed([0.0, 1e200], [1e-200, 1e-200]),
        "equal_effects": joint_q_power_fixed([0.3, 0.3, 0.3], [1.0, 2.0, 3.0]),
        "arrays": joint_q_power_fixed(np.array(theta), np.array(var)) == fixed,
        "random_equal_variances": joint_q_power_random(0.5, [1.0] * 5),
        "random_unequal_variances": joint_q_power_random(0.05, var),
        "random_no_spread": joint_q_power_random(0.0, var),
        "random_alpha": joint_q_power_random(0.05, var, 0.01),
        "refused": {
            "one_segment": attempt(lambda: joint_q_power_fixed([0.1], [1.0])),
            "lengths_differ": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0])),
            "nested": attempt(lambda: joint_q_power_fixed([[0.1, 0.2]], [[1.0, 1.0]])),
            "zero_variance": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0, 0.0])),
            "negative_variance": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0, -1.0])),
            "nan_variance": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0, math.nan])),
            "nan_effect": attempt(lambda: joint_q_power_fixed([0.1, math.nan], [1.0, 1.0])),
            "alpha_zero": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0, 1.0], 0.0)),
            "alpha_one": attempt(lambda: joint_q_power_fixed([0.1, 0.2], [1.0, 1.0], 1.0)),
            "random_negative_spread": attempt(lambda: joint_q_power_random(-0.1, [1.0, 1.0])),
            "random_nan_spread": attempt(lambda: joint_q_power_random(math.nan, [1.0, 1.0])),
            "random_one_segment": attempt(lambda: joint_q_power_random(0.1, [1.0])),
        },
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours no call above reaches, each found by measuring what the
# calls above execute or by planting a change they did not detect. Later lanes append here.
# --------------------------------------------------------------------------------------


@call(
    "directed.pilot_bound_not_finite", "from_summary: a confidence whose chi-square bound overflows"
)
def _() -> Any:
    return {
        "overflows": described(
            lambda: Baseline.from_summary(
                SummaryStats(n=2, mean=1.0, var=1e300), confidence=0.9999999999999999
            )
        ),
        "same_confidence_finite": described(
            lambda: Baseline.from_summary(
                SummaryStats(n=2, mean=1.0, var=1.0), confidence=0.9999999999999999
            )
        ),
    }


@call(
    "directed.distance_from_null",
    "a lift so far from a null next to -1 that the ratio form overflows",
)
def _() -> Any:
    unit = Baseline(mean=1.0, var=1.0)
    near_floor = lambda: STD(null_lift=math.nextafter(-1.0, 0.0))  # noqa: E731
    return {
        "overflowing_ratio": three(unit, near_floor, lift=1e300, n=1_000),
        "ordinary_lift": three(unit, near_floor, lift=0.5, n=1_000),
    }


@call(
    "directed.rate_boundary_sizes",
    "sizing a rate whose alternative is exactly one, or underflows to zero",
)
def _() -> Any:
    return {
        "alternative_rate_one": size(1.0, lambda: Baseline.from_proportion(0.5)),
        "alternative_rate_zero": size(
            -0.9, lambda: Baseline(mean=5e-324, var=5e-324, metric_type="conversion")
        ),
    }


@call(
    "directed.mde_search_corners",
    "MDE search: a degenerate peak, a bounded floor, a null whose lift overflows",
)
def _() -> Any:
    largest = sys.float_info.max

    def overflowed(var: float) -> Callable[[], Any]:
        return lambda: Baseline(mean=1.0, var=var, compliance=math.nextafter(1.0, 0.0))

    less = lambda: STD(null_lift=largest, alternative="less")  # noqa: E731
    return {
        "bounded_peak_at_equal_arms": mde(
            200,
            lambda: Baseline.from_proportion(0.5, cuped_rho=0.3),
            lambda: STD("conversion", alternative="less"),
        ),
        "bounded_null_below_reachable_lifts": every_solver(
            lambda: Baseline(
                mean=0.5, var=0.25, cuped_rho=0.3, compliance=0.5, metric_type="conversion"
            ),
            lambda: STD("conversion", null_lift=-0.6),
            lift=0.1,
            n=5_000,
        ),
        "overflowed_null_decrease": {
            f"var={var!r}": mde(1_000, overflowed(var), less) for var in (1e-300, 1e-10, 1.0, 1e10)
        },
        "overflowed_null_decrease_power": power(1_000, 1e300, overflowed(1.0), less),
    }


@call(
    "directed.size_beyond_float64",
    "a size whose control arm would leave float64: refused, not sized",
)
def _() -> Any:
    unit = Baseline(mean=1.0, var=1.0)
    lopsided = lambda: PowerDesign(allocation=1 - 1e-9)  # noqa: E731
    return {
        "beyond": size(1e-148, unit, design=lopsided),
        "within": size(1e-140, unit, design=lopsided),
    }


@call("directed.saturated_noncentrality", "a standard error so small the noncentrality saturates")
def _() -> Any:
    sharp = lambda: Baseline(mean=1e300, var=5e-324)  # noqa: E731
    return {
        alternative: {
            "increase": power(10**30, 0.5, sharp, lambda a=alternative: STD(alternative=a)),
            "decrease": power(10**30, -0.5, sharp, lambda a=alternative: STD(alternative=a)),
        }
        for alternative in ("two-sided", "greater", "less")
    }


@call(
    "directed.cluster_t_reference",
    "clustered plans on the t reference: one-sided, few clusters, tiny tails",
)
def _() -> Any:
    def clusters(size: float = 5.0, var: float = 1.0, icc: float = 0.05) -> Callable[[], Any]:
        return lambda: Baseline(mean=1.0, var=var, cluster_icc=icc, avg_cluster_size=size)

    def one_sided(alternative: str, **options: Any) -> Callable[[], Any]:
        return lambda: STD(clustered=True, alternative=alternative, **options)

    out: dict[str, Any] = {}
    for alternative in ("greater", "less"):
        for lift in (0.5, -0.5):
            for n in (20, 10_000, 10**14):
                out[f"{alternative}:lift={lift}:n={n}"] = power(
                    n, lift, clusters(), one_sided(alternative)
                )
        out[f"{alternative}:solved"] = three(
            clusters(),
            one_sided(alternative),
            lift=0.5 if alternative == "greater" else -0.5,
            n=400,
        )
    out["two_clusters_per_arm"] = three(clusters(), lift=0.5, n=10)
    out["two_clusters_tiny_tail"] = power(
        10, 1e-9, clusters(var=1e-12, icc=0.3), lambda: STD(clustered=True, alpha=1e-300)
    )
    out["two_clusters_tiny_tail_mde"] = mde(
        10, clusters(var=1e-12, icc=0.3), lambda: STD(clustered=True, alpha=1e-300)
    )
    out["many_clusters"] = three(clusters(size=2.0), lift=1e-6, n=10**12)
    out["secondary"] = three(
        clusters(), lambda: STD(clustered=True, role="secondary", secondaries=3), lift=0.5, n=400
    )
    return out


@call(
    "directed.finite_sample_declared_by_hand",
    "finite_sample on a metric that is not a rate, past standard()",
)
def _() -> Any:
    def by_hand(metric_type: str, **parts: Any) -> Callable[[], Any]:
        return lambda: procedure_with(
            STD(metric_type),
            decision_method={"name": "unadjusted", "conversion_inference": "finite_sample"},
            **parts,
        )

    return {
        "mean": three(mean_baseline, by_hand("mean")),
        "rate_with_winsorization": three(
            sparse_rate, by_hand("conversion", metric={"winsorization": "fixed"}), lift=0.5, n=200
        ),
        "rate_absorbed": three(
            sparse_rate,
            by_hand("conversion", analysis={"variance_adjustment": "factor_absorption"}),
            lift=0.5,
            n=200,
        ),
    }


@call(
    "directed.curve_repeated_sizes",
    "a rate curve whose sizes repeat out of order keeps its row order",
)
def _() -> Any:
    return {
        "power": curve_rows(
            n_per_arm=[100, 200, 100], relative_lift=[0.5, 1.0], baseline=sparse_rate()
        ),
        "mde": curve_rows(n_per_arm=[300, 100, 300], target_power=[0.8], baseline=sparse_rate()),
        "two_procedures": curve_rows(
            n_per_arm=[100, 200],
            relative_lift=[0.5],
            baseline=sparse_rate(),
            procedure=[STD("conversion"), STD("conversion", alpha=0.01)],
        ),
    }


@call("directed.encouragement_control_uptake", "compliance when some control units also take up")
def _() -> Any:
    units = encouragement_units()
    for unit in units:
        if unit["group"] == "control" and int(unit["user_id"][2:]) < 8:
            unit["clicked"] = 1
    frame = pd.DataFrame(units)
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="assignment moves revenue only via uptake"
        ),
        allocation={"control": 0.5, "treatment": 0.5},
    )

    def pilot(data: pd.DataFrame, declared: Any = design) -> Any:
        return from_frame(
            data,
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            design=declared,
            uptake="clicked",
            plan=AnalysisPlan(secondaries=["revenue"]),
        )

    more_in_control = frame.assign(
        clicked=[int(g == "control") for g in frame["group"]],
    )
    return {
        "two_sided": pilot_baselines(pilot(frame), ("revenue",)),
        "one_sided_declared": attempt(
            lambda: pilot_baselines(pilot(frame, encouragement_design()), ("revenue",))
        ),
        "control_takes_up_more": attempt(
            lambda: pilot_baselines(pilot(more_in_control), ("revenue",))
        ),
    }


@call("directed.quantile_text_restore", "a quantile baseline restored from all-text fields")
def _() -> Any:
    baseline = latency_baseline()
    fields = {
        key: [str(v) for v in value] if key == "pilot_values" else str(value)
        for key, value in baseline.model_dump().items()
        if value is not None
    }

    def restored(cls: Any) -> dict[str, Any]:
        value = cls.model_validate_strings(fields)
        return {"class": type(value).__name__, "equal": value == baseline}

    return {
        "through_baseline": attempt(lambda: restored(Baseline)),
        "through_its_own_class": attempt(lambda: restored(QuantileBaseline)),
        "without_pilot_values": attempt(
            lambda: Baseline.model_validate_strings(
                {key: value for key, value in fields.items() if key != "pilot_values"}
            )
        ),
    }


@call("directed.result_pretty_printers", "the fields a PowerResult gives a pretty-printer")
def _() -> Any:
    results: dict[str, Callable[[], Any]] = {
        "fixed": lambda: achieved_power(25_000, 0.02, mean_baseline()),
        "clustered_triggered": lambda: achieved_power(
            4_000,
            0.2,
            mean_baseline(
                cluster_icc=0.2, avg_cluster_size=10.0, trigger_rate=0.2, cluster_participation=0.5
            ),
        ),
        "sequential": lambda: achieved_power(
            5_000, 0.05, mean_baseline(), sequential(), planned_looks=3
        ),
        "quantile": lambda: achieved_power(500, 0.10, latency_baseline()),
        "no_companion_mde": lambda: achieved_power(50, 4.0, Baseline(mean=1.0, var=100.0)),
        "lower_bound": lambda: PowerResult(
            n_per_arm=100,
            n_total=200,
            power=0.5,
            power_lower=0.5,
            power_upper=0.6,
            power_basis="lower_bound",
            mde_relative=0.3,
            effective_var=1.0,
        ),
    }
    return {
        name: attempt(
            lambda build=build: {
                "repr_args": [list(pair) for pair in build().__repr_args__()],
                "text": str(build()),
            }
        )
        for name, build in results.items()
    }


@call(
    "directed.moments_without_covariate", "a CUPED metric declared over moments exported without it"
)
def _() -> Any:
    unadjusted = summary_pilot(summary_frame(pilot_units()), ("revenue",))
    rows = _moment_rows(unadjusted)
    declared = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=Method.cuped(
            covariates=CupedCovariate(name="pre_revenue", kind="continuous")
        ),
    )
    return attempt(
        lambda: planning_baseline(
            *from_moments(rows, metrics=[declared], control="control"), "revenue"
        )
    )


@call(
    "directed.ratio_cuped_pilot",
    "a ratio metric with CUPED: the linearized variance its fit removes",
)
def _() -> Any:
    values = seeded_values()
    sessions = 1.0 + np.random.default_rng(31).poisson(2.0, 200)
    revenue = np.round(sessions * (2.0 + 0.1 * values), 3)
    return {
        "correlated": read_y(lambda: simple_pilot(revenue, denominator=sessions, covariate=values)),
        "unadjusted": read_y(lambda: simple_pilot(revenue, denominator=sessions)),
        "uncorrelated": read_y(
            lambda: simple_pilot(revenue, denominator=sessions, covariate=seeded_values(seed=99))
        ),
        "covariate_repeats_numerator": read_y(
            lambda: simple_pilot(revenue, denominator=[1.0] * 200, covariate=revenue)
        ),
        "constant_covariate": read_y(
            lambda: simple_pilot(revenue, denominator=sessions, covariate=[3.0] * 200)
        ),
        "planned": three(
            lambda: planning_baseline(
                *simple_pilot(revenue, denominator=sessions, covariate=values), "y"
            ),
            lift=0.05,
            n=2_000,
        ),
    }


@call(
    "directed.planned_enclosure",
    "an internal diagnostic, not carried: the enclosure of a count-decided plan",
)
def _() -> Any:
    from increment.power.core import planned_enclosure

    return {
        "rate": attempt(lambda: planned_enclosure(200, 0.5, sparse_rate(), STD("conversion"))),
        "rate_default_procedure": attempt(
            lambda: planned_enclosure(200, 0.5, sparse_rate(), None)  # type: ignore[arg-type]
        ),
        "mean": attempt(lambda: planned_enclosure(200, 0.5, mean_baseline(), STD("mean"))),
        "rate_with_cuped": attempt(
            lambda: planned_enclosure(
                200, 0.5, Baseline.from_proportion(0.10, cuped_rho=0.3), STD("conversion")
            )
        ),
        "below_floor": attempt(lambda: planned_enclosure(1, 0.5, sparse_rate(), STD("conversion"))),
    }


@call(
    "directed.no_declared_design", "a pilot bound without a control group has no baseline to read"
)
def _() -> Any:
    frame = pd.DataFrame(
        {
            "unit": [f"u{i:04d}" for i in range(200)],
            "arm": ["control", "treatment"] * 100,
            "y": seeded_values(),
        }
    )
    return {
        "no_control": attempt(
            lambda: planning_baseline(
                *from_frame(
                    frame,
                    shape="summary",
                    unit="unit",
                    group="arm",
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            )
        ),
        "design_names_the_control": attempt(
            lambda: planning_baseline(
                *from_frame(
                    frame,
                    shape="summary",
                    unit="unit",
                    group="arm",
                    design=Randomized(
                        control_group="control", allocation={"control": 0.5, "treatment": 0.5}
                    ),
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            ).model_dump()
        ),
        "treatment_as_control": attempt(
            lambda: planning_baseline(
                *from_frame(
                    frame,
                    shape="summary",
                    unit="unit",
                    group="arm",
                    control="treatment",
                    metrics=[{"name": "y", "type": "mean"}],
                ),
                "y",
            ).model_dump()
        ),
    }


@call(
    "directed.clustered_trigger_outcomes",
    "clustered trigger pilot whose metric is undefined for some eligible units",
)
def _() -> Any:
    declared = definitions(clustered=True, trigger=True)
    declared["metrics"].append(
        {
            "type": "mean",
            "name": "order_value",
            "entity": "user_id",
            "fact": "purchase",
            "aggregation": "avg_event",
            "window_days": 1,
        }
    )
    declared["experiments"][0]["plan"]["secondaries"].append("order_value")
    units = pilot_units(clustered=True)
    with warehouse(declared, event_rows(units, trigger=True)) as (pilot, _con):
        return {
            "undefined_for_non_purchasers": described(
                lambda: planning_baseline(*pilot, "order_value")
            ),
            "defined_for_all": described(lambda: planning_baseline(*pilot, "revenue")),
        }


@call(
    "directed.q_noncentrality_overflow", "Cochran's Q power when a contrast itself leaves float64"
)
def _() -> Any:
    return {
        "difference_overflows": attempt(lambda: joint_q_power_fixed([1e308, -1e308], [1.0, 1.0])),
        "residual_overflows": attempt(
            lambda: joint_q_power_fixed([0.0, 1e200, -1e200], [1e-250, 1e-250, 1.0])
        ),
        "far_but_finite": attempt(lambda: joint_q_power_fixed([0.0, 100.0], [1.0, 1.0])),
    }


@call(
    "directed.rate_triggered_counts",
    "a triggered rate plan whose analyzed counts fall between integers",
)
def _() -> Any:
    def triggered(rate: float) -> Callable[[], Any]:
        return lambda: sparse_rate().model_copy(update={"trigger_rate": rate})

    return {
        f"trigger_rate={rate}:n={n}": power(n, 0.5, triggered(rate))
        for rate, n in ((0.3, 205), (0.3, 206), (0.5, 205), (0.7, 205))
    }


def registration(model: Any) -> Any:
    """A runtime sequential registration for one metric and one treatment arm."""
    return SequentialRegistration(
        source_id="checkout-experiment",
        definitions_id="immutable-observation-definition-v1",
        control_group="control",
        committed_before_data=True,
        reveal=JointReveal(
            filtration_id="finalized-randomization-units-v1",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=14,
        ),
        models=(model,),
        roster=(SequentialCell(metric=model.metric, group_id="treatment", alpha=Fraction(1, 20)),),
    )


@call(
    "directed.registered_inference", "runtime sequential declarations planning cannot take as input"
)
def _() -> Any:
    def scalar() -> Any:
        return registration(
            ScalarMeanModel(
                metric="revenue",
                rho=Fraction(1, 10),
                start_count=100,
                assignment="iid_fixed_bernoulli_randomization",
                treatment_probability=Fraction(1, 2),
                consistency_and_no_interference=True,
                segment_membership="pre_assignment",
                unit_model="iid_stationary_potential_outcomes",
                moments="finite_2_plus_delta",
                positive_limiting_variance=True,
                positive_population_control=True,
            )
        )

    def likelihood() -> Any:
        prior = PredictivePrior(kind="beta", a=1, b=1)
        return registration(
            SequentialModel(
                metric="converted",
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
            )
        )

    def adjusted() -> Any:
        return InferenceSpec(
            kind="asymptotic_mean",
            adjustments={
                "revenue": PredeclaredAdjustment(coefficient=Fraction(1, 2), center=Fraction(10))
            },
        )

    return {
        "spec_with_registration": attempt(
            lambda: STD(inference=InferenceSpec(kind="asymptotic_mean", registration=scalar()))
        ),
        "spec_with_adjustments": attempt(lambda: STD(inference=adjusted())),
        "asymptotic_mean_object": attempt(
            lambda: procedure_with(inference=AsymptoticMean(registration=scalar()))
        ),
        "always_valid_object": attempt(
            lambda: procedure_with(inference=AlwaysValid(registration=likelihood()))
        ),
    }


@call(
    "directed.quantile_non_positive_bracket",
    "a low quantile whose bracket reaches zero at small sizes",
)
def _() -> Any:
    # Whole numbers, one in ten of them zero: at a small size the bracket around the
    # lower quartile reaches the zeros, where no log-scale interval exists.
    counts = np.round(np.random.default_rng(5).lognormal(1.5, 0.4, 900))
    low = lambda: coarse_baseline([0.0] * 100 + list(counts), quantile=0.25)  # noqa: E731
    return {
        "power_at_20": power(20, 3.0, low),
        "power_at_60": power(60, 3.0, low),
        "power_at_1000": power(1_000, 3.0, low),
        "mde_at_20": mde(20, low),
        "size_passes_over_them": size(3.0, low),
    }


@call(
    "directed.sizes_at_two_to_the_53",
    "the two sizes edges.solver_numbers loses to a shared label, under exact labels",
)
def _() -> Any:
    unit = lambda: Baseline(mean=1.0, var=1.0)  # noqa: E731
    return {
        f"n={n}": {"power": power(n, 1e-9, unit), "mde": mde(n, unit)} for n in (2**53 - 1, 2**53)
    }


@call(
    "directed.rate_decrease_peak",
    "the largest detectable decrease of a rare rate, where failures outnumber successes",
)
def _() -> Any:
    rare = lambda: Baseline.from_proportion(0.1, cuped_rho=0.3)  # noqa: E731
    less = lambda: STD("conversion", alternative="less")  # noqa: E731
    return {
        "found": mde(2_000, rare, less),
        "beyond_the_peak": mde(30, rare, less),
        "unequal_arms": mde(2_000, rare, less, lambda: PowerDesign(allocation=0.8)),
    }


@call(
    "directed.quantile_resolved_pilot",
    "a pilot whose interval spans many repeated values: the last size each arm stays resolved at",
)
def _() -> Any:
    values = np.round(np.random.default_rng(8).lognormal(3.0, 0.5, 4_000), 2)
    pilot = lambda: coarse_baseline(values)  # noqa: E731
    return {
        "beyond_the_pilot": size(0.02, pilot),
        "below_the_pilot": size(0.05, pilot),
        "far_beyond": size(0.004, pilot),
        "unequal_arms": size(0.02, pilot, design=lambda: PowerDesign(allocation=0.3)),
        "power": {n: power(n, 0.02, pilot) for n in (4_000, 20_000, 200_000)},
    }


def three_arm_pilot(slope: float = 0.5, *, sensitivity: bool = False) -> Any:
    """Twice as many control units as in either treatment arm; one covariate slope per side."""
    rng = np.random.default_rng(41)
    arms = ["control", "a", "control", "b"] * 60
    x = np.round(rng.gamma(2.0, 5.0, len(arms)), 3)
    noise = np.round(rng.gamma(2.0, 3.0, len(arms)), 3)
    y = [
        round((1.5 if arm == "control" else slope) * float(a) + float(b) + 20.0, 3)
        for arm, a, b in zip(arms, x, noise, strict=True)
    ]
    cuped = Method.cuped(covariates="x")
    methods = {"sensitivity_methods": [cuped]} if sensitivity else {"decision_method": cuped}
    return from_frame(
        pd.DataFrame(
            {"unit": [f"u{i:04d}" for i in range(len(arms))], "arm": arms, "y": y, "x": x}
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[{"name": "y", "type": "mean", **methods}],
    )


@call(
    "directed.pilot_cuped_fit",
    "CUPED credit from three unequal arms, from opposite slopes, and from a sensitivity method",
)
def _() -> Any:
    sensitivity = lambda: planning_baseline(*three_arm_pilot(sensitivity=True), "y")  # noqa: E731
    return {
        "three_arms": read_y(three_arm_pilot),
        "slope_that_adds_variance": read_y(lambda: three_arm_pilot(-9.0)),
        "sensitivity_only": read_y(lambda: three_arm_pilot(sensitivity=True)),
        "sensitivity_only_planned_by_default": three(sensitivity, lift=0.05, n=500),
        "sensitivity_only_declared": three(
            sensitivity,
            lambda: procedure_with(sensitivity_methods=(CUPED_METHOD,)),
            lift=0.05,
            n=500,
        ),
    }


def clustered_pilot(values: Any, n_clusters: int = 10) -> Any:
    n = len(values)
    return from_frame(
        pd.DataFrame(
            {
                "unit": [f"u{i:04d}" for i in range(n)],
                "arm": ["control", "treatment"] * (n // 2),
                "y": values,
                "store": [f"{'ct'[i % 2]}{(i // 2) % n_clusters}" for i in range(n)],
            }
        ),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[{"name": "y", "type": "mean"}],
        cluster="store",
    )


@call(
    "directed.pilot_cluster_extremes",
    "within-cluster correlation at its cap and at zero; a clustered encouragement pilot",
)
def _() -> Any:
    units = pd.DataFrame(encouragement_units())
    units["store"] = [f"{group[0]}{i % 8}" for i, group in enumerate(units["group"])]

    def encouraged() -> Any:
        return planning_baseline(
            *from_frame(
                units,
                shape="summary",
                unit="user_id",
                group="group",
                metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
                design=encouragement_design(),
                uptake="clicked",
                plan=AnalysisPlan(secondaries=["revenue"]),
                cluster="store",
            ),
            "revenue",
        )

    return {
        "constant_within_clusters": read_y(
            lambda: clustered_pilot([5.0 + (i // 2) % 10 for i in range(200)])
        ),
        "same_mean_in_every_cluster": read_y(
            lambda: clustered_pilot([5.0 + (i // 20) % 10 for i in range(200)])
        ),
        "encouragement": described(encouraged),
        "encouragement_planned": three(encouraged, lift=0.25, n=400),
    }


@call("directed.trigger_silent_arm", "a declared trigger that never fires in one arm")
def _() -> Any:
    out: dict[str, Any] = {}
    for arm in ("control", "treatment"):
        units = [
            {**unit, "viewed": unit["viewed"] and unit["variant"] != arm} for unit in pilot_units()
        ]
        with warehouse(definitions(trigger=True), event_rows(units, trigger=True)) as (pilot, _con):
            out[f"silent_in_{arm}"] = pilot_baselines(pilot, ("revenue",))
    return out


@call("directed.two_faults", "requests with two faults: which refusal wins")
def _() -> Any:
    mean, rate = mean_baseline(), Baseline.from_proportion(0.8, cuped_rho=0.3)
    linear = {
        "name": "cuped_multicovariate",
        "variance_reduction": "cuped_multicovariate",
        "covariates": (
            CupedCovariate(name="pre_revenue", kind="continuous"),
            CupedCovariate(name="pre_visits", kind="continuous"),
        ),
    }
    return {
        "procedure_and_lift": size("0.02", mean, "mean"),
        "design_and_looks_and_lift": size(-2.0, mean, None, {"power": 2.0}, planned_looks=0),
        "looks_and_lift": size(-2.0, mean, planned_looks=0),
        "null_rate_and_size": power(1, 9.0, rate, lambda: STD("conversion", null_lift=0.5)),
        "size_and_lift": power(1, -2.0, mean),
        "size_and_alternative_rate": power(1, 9.0, rate),
        "alternative_rate_and_wrong_side": size(
            9.0, rate, lambda: STD("conversion", alternative="less")
        ),
        "lift_and_few_clusters": power(5, -2.0, lambda: mean_baseline(avg_cluster_size=50.0)),
        "cuped_linear_and_cluster_fields": size(
            0.05, cluster_baseline, lambda: procedure_with(decision_method=linear)
        ),
        "cluster_cuped_and_cluster_prior": size(
            0.05,
            lambda: cluster_baseline(cuped_rho=0.5),
            lambda: procedure_with(STD(clustered=True), prior_present=True),
        ),
        "baseline_mean_and_var": attempt(lambda: Baseline(mean=-1.0, var=-1.0)),
        "baseline_rho_and_compliance": attempt(
            lambda: Baseline(mean=1.0, var=1.0, cuped_rho=2.0, compliance=2.0)
        ),
        "baseline_type_and_missing": attempt(lambda: Baseline(mean="x")),  # type: ignore[call-arg]
        "role_and_alpha": attempt(lambda: STD(role="secondary", alpha=2.0)),
        "curve_both_and_empty": curve_rows(
            n_per_arm=[], relative_lift=[0.1], target_power=[0.8], baseline=mean
        ),
        "curve_procedure_and_size": curve_rows(
            n_per_arm=[1], relative_lift=[0.1], baseline=mean, procedure=["mean"]
        ),
        "curve_size_and_empty_lifts": curve_rows(n_per_arm=[1], relative_lift=[], baseline=mean),
        "curve_rate_and_workers": curve_rows(
            n_per_arm=[10], relative_lift=[0.1], baseline=mean, units_per_week=0, max_workers=0
        ),
        "curve_rate_and_lift": curve_rows(
            n_per_arm=[10], relative_lift=[-3.0], baseline=mean, units_per_week=0
        ),
    }


@call("directed.retention_pilot", "a retention pilot from a daily panel: a rate of its own kind")
def _() -> Any:
    rows = [
        {
            "user_id": f"u{user:03d}",
            "variant": ("control", "treatment")[user % 2],
            "date": dt.date(2025, 1, 10) + dt.timedelta(days=day),
            "exposed": dt.date(2025, 1, 10),
            "active": int(day == 0 or (user * 7 + day * 3) % 11 < 2),
        }
        for user in range(200)
        for day in range(5)
    ]
    return described(
        lambda: planning_baseline(
            *from_frame(
                pd.DataFrame(rows),
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                exposure_date="exposed",
                control="control",
                metrics=[
                    MetricSpec(
                        name="returned",
                        type="retention",
                        value_column="active",
                        threshold_days=(1, 3),
                    )
                ],
            ),
            "returned",
        )
    )


@call(
    "directed.participation_rounding",
    "pilot ratios whose floats fall just short of a whole cluster, or of one unit per cluster",
)
def _() -> Any:
    def triggered(size: float, rate: float, share: float, **fields: Any) -> Callable[[], Any]:
        return lambda: mean_baseline(
            avg_cluster_size=size, trigger_rate=rate, cluster_participation=share, **fields
        )

    # 100 clusters times 0.29 is 28.999999999999996 in floats, and 29 clusters contribute.
    whole = triggered(10.0, 0.5, 0.29, cluster_icc=0.05)
    # A of K clusters contribute one unit each out of a * K assigned.
    a, k, contributing = 3, 7, 5
    one = triggered(float(a), contributing / (a * k), contributing / k)
    return {
        "whole_clusters": power(1_000, 0.2, whole),
        "one_unit_each": described(one),
        "one_unit_each_with_icc": described(
            triggered(float(a), contributing / (a * k), contributing / k, cluster_icc=0.05)
        ),
    }


@call(
    "directed.cluster_critical_value_beyond_float64",
    "two clusters per arm at a level whose t quantile leaves float64",
)
def _() -> Any:
    pair = lambda: mean_baseline(avg_cluster_size=5.0)  # noqa: E731
    tiny = lambda: STD(clustered=True, alpha=1e-320)  # noqa: E731
    return {"power": power(10, 0.5, pair, tiny), "mde": mde(10, pair, tiny)}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
