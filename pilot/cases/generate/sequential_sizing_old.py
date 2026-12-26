"""Numeric snapshot of the public behaviour of sequential sizing in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/sequential_sizing_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python sequential_sizing_old.py write <path.json>   record every call's public output
    python sequential_sizing_old.py compare <path>      recompute and print every difference; exit 1 if any
    python sequential_sizing_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The feature is the sizing half of sequential monitoring: the three solvers and the curve of
``increment.power`` under ``ArmPlanningProcedure.standard(inference=InferenceSpec(
kind="asymptotic_mean"))``, and the documented functions of ``increment.power.sequential``.
Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.power``, ``increment.power.sequential`` and ``increment.workflows``.
Inputs are literal or seeded; nothing touches the network, a clock or a warehouse, and
nothing is drawn or simulated.

A call plans ``LOOKS`` (four) looks unless it is about the schedule: the default of 14 gives
the same kind of answer several times more slowly.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import polars as pl

import increment
from increment import (
    AnalysisPlan,
    InferenceSpec,
    MethodSpec,
    MetricSpec,
    Randomized,
    from_frame,
    run,
)
from increment.estimators import (
    AsymptoticMean,
    Baseline,
    FixedInference,
    JointReveal,
    PowerDesign,
    PredeclaredAdjustment,
    ScalarMeanModel,
    SequentialCell,
    SequentialCompliancePolicy,
    SequentialRegistration,
)
from increment.power import (
    ArmPlanningProcedure,
    FamilyPolicy,
    PlanningFamilyExpansion,
    RelativeDecisionPolicy,
    achieved_power,
    minimum_detectable_effect,
    power_curve,
    required_sample_size,
)
from increment.power import sequential as kernel
from increment.workflows import planning_baseline

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

LOOKS = 4
N = 2000
LIFT = 0.05


# --------------------------------------------------------------------------------------
# Inputs: baselines, procedures and designs, as plain functions.
# --------------------------------------------------------------------------------------


def sequential(metric_type: str = "mean", **options: Any) -> Any:
    """The documented sequential procedure, with ``standard``'s other options."""
    return ArmPlanningProcedure.standard(
        metric_type, inference=InferenceSpec(kind="asymptotic_mean"), **options
    )


def planning_spec() -> Any:
    """The boundary family the documented procedure plans with, for ``increment.power.sequential``."""
    return sequential().inference


def mean_baseline(**fields: Any) -> Any:
    return Baseline(mean=20.0, var=400.0, **fields)


def conversion_baseline(rate: float = 0.10, **fields: Any) -> Any:
    return Baseline.from_proportion(rate, **fields)


def retention_baseline() -> Any:
    return Baseline(mean=0.4, var=0.24, metric_type="retention")


def ratio_baseline() -> Any:
    return Baseline.from_ratio(3.0, 2.0, 4.0, 1.0, 0.5)


def declared(**changes: Any) -> Any:
    """The sequential standard procedure rebuilt through the full constructor, fields changed."""
    base = sequential()
    fields = {name: getattr(base, name) for name in type(base).model_fields}
    fields.update(changes)
    return ArmPlanningProcedure(**fields)


def family_decision(axes: tuple[str, ...], alternative: str = "greater") -> Any:
    """A Bonferroni family of three over ``axes`` at nominal alpha 0.05."""
    return {
        "decision": RelativeDecisionPolicy(
            alternative=alternative,
            null_lift=0.0,
            family=FamilyPolicy(kind="bonferroni", axes=axes, nominal_alpha=0.05),
        ),
        "family_expansion": PlanningFamilyExpansion(family_size=3),
    }


def scalar_registration() -> Any:
    """An explicit runtime registration of one scalar-mean metric."""
    return SequentialRegistration(
        source_id="experiment",
        definitions_id="immutable-definition-v1",
        control_group="control",
        committed_before_data=True,
        reveal=JointReveal(
            filtration_id="joint-units-v1",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=14,
        ),
        models=(
            ScalarMeanModel(
                metric="revenue",
                rho=Fraction(1, 4),
                start_count=2,
                assignment="iid_fixed_bernoulli_randomization",
                treatment_probability=Fraction(1, 2),
                consistency_and_no_interference=True,
                segment_membership="pre_assignment",
                unit_model="iid_stationary_potential_outcomes",
                moments="finite_2_plus_delta",
                positive_limiting_variance=True,
                positive_population_control=True,
            ),
        ),
        roster=(SequentialCell(metric="revenue", group_id="treatment", alpha=Fraction(1, 20)),),
    )


def revenue_frame(n: int = 400, seed: int = 21, effect: float = 1.0) -> Any:
    """The sequential-inference guide's seeded revenue frame, as a polars frame."""
    rng = Random(seed)
    arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(n)]
    return pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(n)],
            "variant": arms,
            "enrolled_on": list(range(n)),
            "revenue": [10.0 + rng.uniform(-2, 2) + effect * (arm == "treatment") for arm in arms],
        }
    )


def pilot_frame(library: str) -> Any:
    """A seeded pilot of 600 units with no effect, in one dataframe library."""
    frame = revenue_frame(600, seed=7, effect=0.0).drop("enrolled_on")
    return {"polars": frame, "pandas": frame.to_pandas(), "pyarrow": frame.to_arrow()}[library]


# --------------------------------------------------------------------------------------
# Shared reading helpers: the three solvers on one plan.
# --------------------------------------------------------------------------------------


def _made(value: Any) -> Any:
    """An input, built here when it was given as a function, so its refusal is recorded."""
    return value() if callable(value) else value


def size(
    lift: Any = LIFT,
    baseline: Any = mean_baseline,
    procedure: Any = sequential,
    design: Any = None,
    looks: Any = LOOKS,
) -> Any:
    return attempt(
        lambda: required_sample_size(
            lift, _made(baseline), _made(procedure), _made(design), planned_looks=looks
        )
    )


def power(
    n: Any = N,
    lift: Any = LIFT,
    baseline: Any = mean_baseline,
    procedure: Any = sequential,
    design: Any = None,
    looks: Any = LOOKS,
) -> Any:
    return attempt(
        lambda: achieved_power(
            n, lift, _made(baseline), _made(procedure), _made(design), planned_looks=looks
        )
    )


def mde(
    n: Any = N,
    baseline: Any = mean_baseline,
    procedure: Any = sequential,
    design: Any = None,
    looks: Any = LOOKS,
) -> Any:
    return attempt(
        lambda: minimum_detectable_effect(
            n, _made(baseline), _made(procedure), _made(design), planned_looks=looks
        )
    )


def trio(
    baseline: Any = mean_baseline,
    procedure: Any = sequential,
    *,
    lift: Any = LIFT,
    n: Any = N,
    design: Any = None,
    looks: Any = LOOKS,
) -> dict[str, Any]:
    """Size at ``lift``, power at ``n`` and ``lift``, and the detectable effect at ``n``."""
    return {
        "size": size(lift, baseline, procedure, design, looks),
        "power": power(n, lift, baseline, procedure, design, looks),
        "mde": mde(n, baseline, procedure, design, looks),
    }


def curve(backend: str = "polars", **arguments: Any) -> Any:
    """A sequential curve as a frame; four looks and the mean baseline unless given."""
    arguments.setdefault("baseline", mean_baseline)
    arguments.setdefault("procedure", sequential)
    arguments.setdefault("planned_looks", LOOKS)

    def frame() -> Any:
        built = {name: _made(value) for name, value in arguments.items()}
        return power_curve(**built).to_frame(backend)

    return attempt(frame)


def enclosure(*arguments: Any) -> Any:
    """``sequential_power_enclosure`` with the two properties a reader takes from it."""

    def read() -> Any:
        found = kernel.sequential_power_enclosure(planning_spec(), *arguments)
        return {"fields": found, "half_width": found.half_width, "cheap": found.cheap}

    return attempt(read)


def crossing(*arguments: Any) -> dict[str, Any]:
    """Power and expected information fraction of one count-free schedule."""
    return {
        "power": attempt(lambda: kernel.sequential_power(planning_spec(), *arguments)),
        "expected_fraction": attempt(
            lambda: kernel.sequential_expected_information_fraction(planning_spec(), *arguments)
        ),
    }


def bounds(fractions: Any, se_full: Any = 0.03, alpha: Any = 0.05, *more: Any) -> Any:
    return attempt(
        lambda: kernel.planning_bounds(planning_spec(), fractions, se_full, alpha, *more)
    )


# --------------------------------------------------------------------------------------
# guide.*: the examples of the power-analysis guide and the planning reference
# --------------------------------------------------------------------------------------


@call(
    "guide.sequential_planning",
    "power-analysis guide: size a mean metric for 14 planned looks, read inference_to_declare",
)
def guide_sequential_planning() -> Any:
    baseline = Baseline(mean=20.0, var=400.0)

    def example() -> Any:
        procedure = ArmPlanningProcedure.standard(
            "mean", inference=increment.InferenceSpec(kind="asymptotic_mean")
        )
        sized = required_sample_size(0.02, baseline, procedure, planned_looks=14)
        runtime_inference = sized.inference_to_declare
        return {"sized": sized, "runtime_inference": runtime_inference}

    return attempt(example)


@call(
    "guide.sequential_curve",
    "the guide's power grid under a sequential procedure: expected stopping size and duration",
)
def guide_sequential_curve() -> Any:
    return {
        "power": curve(
            n_per_arm=[5_000, 10_000, 20_000],
            relative_lift=[0.01, 0.02, 0.05],
            units_per_week=50_000,
        ),
        "mde": curve(n_per_arm=[5_000, 10_000, 20_000], target_power=[0.80, 0.90]),
    }


@call(
    "guide.solver_defaults",
    "the three solver signatures with planned_looks omitted (14), beside the fixed-horizon answer",
)
def guide_solver_defaults() -> Any:
    return {
        "sequential": trio(looks=None),
        "fixed": trio(procedure=None, looks=None),
        "fixed_looks_given": power(procedure=None, looks=3),
    }


@call(
    "guide.look_schedule",
    "planned looks resolve to integer counts: two per arm is one look, repeated counts merge",
)
def guide_look_schedule() -> Any:
    out = {f"n={n}": power(n, 0.5, looks=14) for n in (2, 3, 5, 20)}
    out["n=2,mde"] = mde(2, looks=14)
    out["n=10,looks=1000"] = power(10, 0.5, looks=1000)
    out["n=3,looks=1"] = power(3, 0.5, looks=1)
    return out


@call(
    "guide.one_sided_boundaries",
    "sequential-contracts: alpha for a one-sided secondary, twice alpha for a primary or guardrail",
)
def guide_one_sided_boundaries() -> Any:
    return {
        "primary_greater": power(procedure=lambda: sequential(alternative="greater")),
        "guardrail_increase": power(
            procedure=lambda: sequential(role="guardrail", preferred_direction="increase")
        ),
        "secondary_greater": power(
            procedure=lambda: sequential(role="secondary", secondaries=1, alternative="greater")
        ),
        "secondary_two_sided": power(procedure=lambda: sequential(role="secondary", secondaries=1)),
        "primary_two_sided": power(),
    }


# --------------------------------------------------------------------------------------
# kernel.*: the documented functions of increment.power.sequential
# --------------------------------------------------------------------------------------


@call(
    "kernel.planning_bounds",
    "z boundaries of a look schedule: exit side, a partial schedule, alpha, se_full",
)
def kernel_planning_bounds() -> Any:
    quarters = [0.25, 0.5, 0.75, 1.0]
    return {
        "both": bounds(quarters),
        "upper": bounds(quarters, 0.03, 0.05, "upper"),
        "partial": bounds([0.1, 0.2]),
        "final_only": bounds((1.0,)),
        "array": bounds(np.array(quarters)),
        "other_se": bounds(quarters, 123.0),
        "alpha=0.01": bounds(quarters, 0.03, 0.01),
        "alpha=0.2": bounds(quarters, 0.03, 0.2),
        "alpha=0.2,upper": bounds(quarters, 0.03, 0.2, "upper"),
        "tiny_times": bounds([5e-324, 1e-300, 1.0]),
        "tiny_alpha": bounds([5e-324, 1.0], 0.03, 5e-324),
        "upper,alpha=0.5": bounds(quarters, 0.03, 0.5, "upper"),
        "upper,alpha=0.6": bounds(quarters, 0.03, 0.6, "upper"),
        "upper,alpha=0.999999": bounds(quarters, 0.03, 0.999999, "upper"),
        "both,alpha=0.999999": bounds(quarters, 0.03, 0.999999),
    }


@call(
    "kernel.crossing",
    "power and expected information fraction: looks 1, 2, 3, 4 and the default, both exit sides",
)
def kernel_crossing() -> Any:
    out: dict[str, Any] = {}
    for looks in (None, 1, 2, 3, 4):
        out[f"looks={looks}"] = crossing(0.1, 0.03, 0.05, looks)
        out[f"looks={looks},upper"] = crossing(0.1, 0.03, 0.05, looks, "upper")
    out["positional_default"] = crossing(0.1, 0.03, 0.05)
    out["numpy_looks"] = crossing(0.1, 0.03, 0.05, np.int64(4))
    return out


@call(
    "kernel.drift",
    "drift sign and size: zero, negative, wrong-side for an upper exit, saturating, infinite",
)
def kernel_drift() -> Any:
    out: dict[str, Any] = {}
    for delta in (0.0, -0.1, 0.01, 0.3, 1e6, -1e6, math.inf, -math.inf):
        out[f"delta={delta}"] = crossing(delta, 0.03, 0.05, 4)
        out[f"delta={delta},upper"] = crossing(delta, 0.03, 0.05, 4, "upper")
    out["se=1e-300"] = crossing(1e300, 1e-300, 0.05, 4)
    out["se=5e-324"] = crossing(1e-320, 5e-324, 0.05, 4)
    out["se=1e300"] = crossing(0.1, 1e300, 0.05, 4)
    return out


@call(
    "kernel.enclosure",
    "the certified enclosure's fields: resolved, saturated, infinite drift, beyond the look limit",
)
def kernel_enclosure() -> Any:
    return {
        "looks=4": enclosure(0.1, 0.03, 0.05, 4),
        "looks=4,upper": enclosure(0.1, 0.03, 0.05, 4, "upper"),
        "looks=1": enclosure(0.1, 0.03, 0.05, 1),
        "default": enclosure(0.1, 0.03, 0.05),
        "null": enclosure(0.0, 0.03, 0.05, 4),
        "saturated": enclosure(1e6, 0.03, 0.05, 4),
        "saturated_down,upper": enclosure(-1e6, 0.03, 0.05, 4, "upper"),
        "infinite": enclosure(math.inf, 0.03, 0.05, 4),
        "looks=257": enclosure(0.1, 0.03, 0.05, 257),
    }


@call(
    "kernel.look_limits",
    "the 256-look limit: power resolves at 256 while expected fraction meets the work limit",
)
def kernel_look_limits() -> Any:
    return {
        "looks=256": crossing(0.1, 0.03, 0.05, 256),
        "looks=257": crossing(0.1, 0.03, 0.05, 257),
        "looks=1000": crossing(0.1, 0.03, 0.05, 1000),
    }


@call(
    "kernel.alpha",
    "alpha between its ends: tiny, neighbouring floats of 0.05, a half and nearly one",
)
def kernel_alpha() -> Any:
    out: dict[str, Any] = {}
    below, above = math.nextafter(0.05, 0.0), math.nextafter(0.05, 1.0)
    for alpha in (1e-12, 0.01, below, 0.05, above, 0.2, 0.5, 0.999999):
        out[f"alpha={alpha}"] = crossing(0.1, 0.03, alpha, 4)
        out[f"alpha={alpha},upper"] = crossing(0.1, 0.03, alpha, 4, "upper")
    out["alpha=1e-300"] = attempt(
        lambda: kernel.sequential_power(planning_spec(), 0.1, 0.03, 1e-300, 4)
    )
    return out


@call(
    "kernel.refusals",
    "refused values and types: se_full, alpha, fractions, planned_looks, a spec that is not planning's",
)
def kernel_refusals() -> Any:
    out: dict[str, Any] = {}
    for se_full in (0.0, -1.0, math.inf, math.nan):
        out[f"se_full={se_full}"] = crossing(0.1, se_full, 0.05, 4)
        out[f"se_full={se_full},bounds"] = bounds([0.5, 1.0], se_full)
        out[f"se_full={se_full},enclosure"] = enclosure(0.1, se_full, 0.05, 4)
    for alpha in (0.0, 1.0, -0.1, 1.5, math.nan):
        out[f"alpha={alpha}"] = crossing(0.1, 0.03, alpha, 4)
        out[f"alpha={alpha},bounds"] = bounds([0.5, 1.0], 0.03, alpha)
    out["fractions=[]"] = bounds([])
    out["fractions>1"] = bounds([0.5, 1.5])
    out["fractions=0"] = bounds([0.0, 1.0])
    out["fractions_nan"] = bounds([math.nan])
    out["fractions_repeat"] = bounds([0.5, 0.5])
    out["fractions_decrease"] = bounds([0.75, 0.5, 1.0])
    for looks in (0, -1, 2.0, True, "4"):
        out[f"looks={looks!r}"] = crossing(0.1, 0.03, 0.05, looks)
    specs: dict[str, Callable[[], Any]] = {
        "None": lambda: None,
        "kind": lambda: "asymptotic_mean",
        "InferenceSpec": lambda: InferenceSpec(kind="asymptotic_mean"),
        "FixedInference": FixedInference,
        "AsymptoticMean": lambda: AsymptoticMean(registration=scalar_registration()),
    }
    for name, spec in specs.items():
        out[f"spec={name}"] = attempt(
            lambda spec=spec: kernel.sequential_power(spec(), 0.1, 0.03, 0.05, 4)
        )
        out[f"spec={name},bounds"] = attempt(
            lambda spec=spec: kernel.planning_bounds(spec(), [0.5, 1.0], 0.03, 0.05)
        )
        out[f"spec={name},expected"] = attempt(
            lambda spec=spec: kernel.sequential_expected_information_fraction(
                spec(), 0.1, 0.03, 0.05, 4
            )
        )
    return out


@call(
    "kernel.unvalidated",
    "inputs the kernel does not check: a NaN drift and an exit side that is neither value",
)
def kernel_unvalidated() -> Any:
    return {
        "delta=nan,enclosure": enclosure(math.nan, 0.03, 0.05, 1),
        "delta=nan": crossing(math.nan, 0.03, 0.05, 1),
        "exit_side=lower": crossing(0.1, 0.03, 0.05, 4, "lower"),
        "exit_side=lower,bounds": bounds([0.5, 1.0], 0.03, 0.05, "lower"),
    }


@call("kernel.limits", "the documented limits of the recursion and the inverse searches")
def kernel_limits() -> Any:
    return {
        "DEFAULT_PLANNED_LOOKS": kernel.DEFAULT_PLANNED_LOOKS,
        "MAX_WALK_LOOKS": kernel.MAX_WALK_LOOKS,
        "MAX_WALK_WORK": kernel.MAX_WALK_WORK,
        "NODES_MAX": kernel.NODES_MAX,
        "MAX_EVALUATIONS": kernel.MAX_EVALUATIONS,
        "RESOLUTION_MULTIPLE": kernel.RESOLUTION_MULTIPLE,
    }


# --------------------------------------------------------------------------------------
# option.*: every documented option of a sequential plan
# --------------------------------------------------------------------------------------


@call("option.metric_types", "mean, conversion, retention and ratio plans; quantile is refused")
def option_metric_types() -> Any:
    return {
        "mean": trio(),
        "conversion": trio(
            conversion_baseline, lambda: sequential("conversion"), lift=0.10, n=5000
        ),
        "retention": trio(retention_baseline, lambda: sequential("retention"), lift=0.10),
        "ratio": trio(ratio_baseline, lambda: sequential("ratio")),
        "quantile": trio(mean_baseline, lambda: sequential("quantile")),
        "retention,mean_baseline": power(procedure=lambda: sequential("retention")),
        "mean,conversion_baseline": power(baseline=conversion_baseline),
    }


@call(
    "option.alternative",
    "two-sided, greater and less: each solver, and a supplied lift on the wrong side",
)
def option_alternative() -> Any:
    def greater() -> Any:
        return sequential(alternative="greater")

    def less() -> Any:
        return sequential(alternative="less")

    return {
        "two-sided": trio(),
        "two-sided,decrease": trio(lift=-0.05),
        "greater": trio(procedure=greater),
        "less": trio(procedure=less, lift=-0.05),
        "greater,wrong_side": trio(procedure=greater, lift=-0.05),
        "less,wrong_side": trio(procedure=less, lift=0.05),
    }


@call(
    "option.role",
    "primary, secondary and guardrail; comparisons split a primary's alpha, never a guardrail's",
)
def option_role() -> Any:
    procedures: dict[str, Callable[[], Any]] = {
        "primary": sequential,
        "primary,comparisons=3": lambda: sequential(comparisons=3),
        "primary,comparisons=3,greater": lambda: sequential(comparisons=3, alternative="greater"),
        "secondary,m=1": lambda: sequential(role="secondary", secondaries=1),
        "secondary,m=3": lambda: sequential(role="secondary", secondaries=3),
        "secondary,m=3,greater": lambda: sequential(
            role="secondary", secondaries=3, alternative="greater"
        ),
        "secondary,m=3,less": lambda: sequential(
            role="secondary", secondaries=3, alternative="less"
        ),
        "secondary,m=40": lambda: sequential(role="secondary", secondaries=40),
        "guardrail,increase": lambda: sequential(role="guardrail", preferred_direction="increase"),
        "guardrail,decrease": lambda: sequential(role="guardrail", preferred_direction="decrease"),
        "guardrail,greater": lambda: sequential(role="guardrail", alternative="greater"),
        "guardrail,comparisons=3": lambda: sequential(
            role="guardrail", preferred_direction="increase", comparisons=3
        ),
    }
    out: dict[str, Any] = {}
    for name, procedure in procedures.items():
        lift = -LIFT if "decrease" in name or "less" in name else LIFT
        out[name] = {
            "alpha": attempt(lambda procedure=procedure: procedure().compiled_alpha),
            "power": power(N, lift, procedure=procedure),
        }
    out["primary,comparisons=3"]["size"] = size(procedure=procedures["primary,comparisons=3"])
    out["secondary,m=3"] |= trio(procedure=procedures["secondary,m=3"])
    out["guardrail,decrease"] |= trio(procedure=procedures["guardrail,decrease"], lift=-LIFT)
    return out


@call(
    "option.secondary_level",
    "a sequential secondary's level min(alpha, q/m): q and alpha each binding, and q alone",
)
def option_secondary_level() -> Any:
    levels = {
        "q=0.1,m=4": {"secondaries": 4},
        "q=0.2,m=4": {"secondaries": 4, "q": 0.2},
        "q=0.2,m=4,alpha=0.01": {"secondaries": 4, "q": 0.2, "alpha": 0.01},
        "q=0.2,m=1": {"secondaries": 1, "q": 0.2},
        "q=0.02,m=1": {"secondaries": 1, "q": 0.02},
        "q=0.999,m=1,alpha=0.9": {"secondaries": 1, "q": 0.999, "alpha": 0.9},
        "q=1,m=2": {"secondaries": 2, "q": 1.0},
        "q=0,m=2": {"secondaries": 2, "q": 0.0},
        "m=0": {"secondaries": 0},
    }
    out: dict[str, Any] = {}
    for name, options in levels.items():

        def procedure(options: dict[str, Any] = options) -> Any:
            return sequential(role="secondary", **options)

        out[name] = {
            "alpha": attempt(lambda procedure=procedure: procedure().compiled_alpha),
            "power": power(procedure=procedure),
        }
    return out


@call(
    "option.compliance_policy",
    "an uptake policy joins a secondary family when family=True; a primary is unchanged",
)
def option_compliance_policy() -> Any:
    def diluted() -> Any:
        return mean_baseline(compliance=0.5)

    def policy(**fields: Any) -> Any:
        return SequentialCompliancePolicy(alpha=0.05, **fields)

    procedures: dict[str, Callable[[], Any]] = {
        "secondary,family": lambda: sequential(
            role="secondary", secondaries=2, compliance=policy(family=True)
        ),
        "secondary,not_family": lambda: sequential(
            role="secondary", secondaries=2, compliance=policy()
        ),
        "secondary,none": lambda: sequential(role="secondary", secondaries=2),
        "primary": lambda: sequential(compliance=policy()),
    }
    out: dict[str, Any] = {}
    for name, procedure in procedures.items():
        out[name] = {
            "alpha": attempt(lambda procedure=procedure: procedure().compiled_alpha),
            "identification": attempt(
                lambda procedure=procedure: procedure().analysis.identification
            ),
            "power": power(baseline=diluted, procedure=procedure),
        }
    out["secondary,family"]["size"] = size(
        baseline=diluted, procedure=procedures["secondary,family"]
    )
    out["primary,full_compliance_baseline"] = power(procedure=procedures["primary"])
    out["fixed_horizon"] = attempt(lambda: ArmPlanningProcedure.standard(compliance=policy()))
    return out


@call("option.null_lift", "a null away from zero: each side, each alternative, a bounded metric")
def option_null_lift() -> Any:
    return {
        "0.01": trio(procedure=lambda: sequential(null_lift=0.01)),
        "-0.01,less": trio(
            procedure=lambda: sequential(null_lift=-0.01, alternative="less"), lift=-0.05
        ),
        "0.01,greater": trio(procedure=lambda: sequential(null_lift=0.01, alternative="greater")),
        "0.01,lift_below": power(N, 0.0, procedure=lambda: sequential(null_lift=0.01)),
        "0.01,lift_at_null": trio(procedure=lambda: sequential(null_lift=0.01), lift=0.01),
        "0.05,conversion": trio(
            conversion_baseline, lambda: sequential("conversion", null_lift=0.05), lift=0.15, n=5000
        ),
        "-0.5,conversion": power(
            N, 0.05, conversion_baseline, lambda: sequential("conversion", null_lift=-0.5)
        ),
        "0.01,compliance=0.7": trio(
            lambda: mean_baseline(compliance=0.7), lambda: sequential(null_lift=0.01)
        ),
        "-1": power(procedure=lambda: sequential(null_lift=-1.0)),
        "0.3,rate_above_one": power(
            N,
            0.05,
            lambda: conversion_baseline(0.8),
            lambda: sequential("conversion", null_lift=0.3),
        ),
    }


@call(
    "option.alpha",
    "alpha: default, typical, both ends, outside; one-sided needs alpha below a half",
)
def option_alpha() -> Any:
    out: dict[str, Any] = {}
    for alpha in (0.05, 0.01, 0.2, 1e-9, 1e-300, 0.5, 0.999999, 0.0, 1.0):
        out[f"alpha={alpha}"] = power(procedure=lambda alpha=alpha: sequential(alpha=alpha))
        out[f"alpha={alpha},greater"] = power(
            procedure=lambda alpha=alpha: sequential(alpha=alpha, alternative="greater")
        )
    out["alpha=0.01"] = trio(procedure=lambda: sequential(alpha=0.01))
    out["alpha=0.4999,greater"] = power(
        procedure=lambda: sequential(alpha=0.4999, alternative="greater")
    )
    return out


@call(
    "option.target_power",
    "PowerDesign.power: default, typical, near both ends, outside, either side of the null's own",
)
def option_target_power() -> Any:
    out: dict[str, Any] = {}
    for target in (0.5, 0.95):
        out[f"power={target}"] = trio(design=lambda target=target: PowerDesign(power=target))
    for target in (0.2, 0.9999, 0.0061, 0.006, 1e-12, 0.0, 1.0):
        out[f"power={target},mde"] = mde(design=lambda target=target: PowerDesign(power=target))
    out["design_as_mapping"] = power(design={"power": 0.9})
    out["design_mapping_out_of_range"] = power(design={"power": 0.0})
    return out


@call(
    "option.allocation",
    "PowerDesign.allocation: equal, unequal either way, near both ends, outside",
)
def option_allocation() -> Any:
    out: dict[str, Any] = {}
    for share in (0.3, 0.7):
        out[f"allocation={share}"] = trio(design=lambda share=share: PowerDesign(allocation=share))
    for share in (0.001, 0.01, 0.1, 0.9, 0.99, 0.0, 1.0):
        out[f"allocation={share},power"] = power(
            design=lambda share=share: PowerDesign(allocation=share)
        )
    out["allocation=0.001,size"] = size(0.5, design=lambda: PowerDesign(allocation=0.001))
    out["allocation=0.95,size"] = size(0.5, design=lambda: PowerDesign(allocation=0.95))
    out["allocation=0.3,power=0.9"] = trio(design=lambda: PowerDesign(power=0.9, allocation=0.3))
    return out


@call("option.planned_looks", "planned_looks 1, 2, 8 and 32 against the four used elsewhere")
def option_planned_looks() -> Any:
    out = {f"looks={looks}": trio(looks=looks) for looks in (1, 2, 8)}
    out["looks=32,power"] = power(looks=32)
    out["looks=numpy"] = power(looks=np.int64(4))
    out["n=numpy"] = power(np.int64(N))
    return out


@call(
    "option.baseline_adjustments",
    "CUPED, factor absorption and compliance on the baseline; CUPED credit follows the decision",
)
def option_baseline_adjustments() -> Any:
    return {
        "cuped_rho=0.6": trio(lambda: mean_baseline(cuped_rho=0.6)),
        "cuped_rho=-0.6": power(baseline=lambda: mean_baseline(cuped_rho=-0.6)),
        "cuped_rho=0.99": power(baseline=lambda: mean_baseline(cuped_rho=0.99)),
        "cuped_rho=0.5,conversion": power(
            5000,
            0.10,
            lambda: conversion_baseline(cuped_rho=0.5),
            lambda: sequential("conversion"),
        ),
        "icc=0.3": trio(lambda: Baseline.from_absorption(20.0, 400.0, 0.3)),
        "compliance=0.5": trio(lambda: mean_baseline(compliance=0.5)),
        "compliance=0.001": power(baseline=lambda: mean_baseline(compliance=1e-3)),
        "cuped_rho=0.6,compliance=0.5,icc=0.3": power(
            baseline=lambda: mean_baseline(cuped_rho=0.6, compliance=0.5, icc=0.3)
        ),
        "decision_cuped": trio(
            lambda: mean_baseline(cuped_rho=0.6),
            lambda: declared(decision_method=MethodSpec(name="cuped", variance_reduction="cuped")),
        ),
        "sensitivity_only_cuped": power(
            baseline=lambda: mean_baseline(cuped_rho=0.6),
            procedure=lambda: declared(
                sensitivity_methods=(MethodSpec(name="cuped", variance_reduction="cuped"),)
            ),
        ),
    }


@call(
    "option.declared_family",
    "the full constructor: a segment family plans at alpha, an arm family at twice alpha",
)
def option_declared_family() -> Any:
    def breakout() -> Any:
        return sequential().analysis.model_copy(update={"view": "breakout", "segmented": True})

    return {
        "standard_rebuilt": trio(procedure=declared),
        "segment,greater": trio(
            procedure=lambda: declared(analysis=breakout(), **family_decision(("segment",)))
        ),
        "arm,greater": trio(procedure=lambda: declared(**family_decision(("arm",)))),
        "metric_arm,greater": trio(
            procedure=lambda: declared(**family_decision(("metric", "arm")))
        ),
        "segment,two-sided": power(
            procedure=lambda: declared(
                analysis=breakout(), **family_decision(("segment",), "two-sided")
            )
        ),
        "fixed_threshold_winsorization": power(
            procedure=lambda: declared(
                metric=sequential().metric.model_copy(update={"winsorization": "fixed"})
            )
        ),
    }


@call("option.declared_procedure", "what standard() builds for a sequential plan, by role")
def option_declared_procedure() -> Any:
    return {
        "primary": attempt(sequential),
        "secondary": attempt(lambda: sequential(role="secondary", secondaries=3)),
        "secondary,compliance": attempt(
            lambda: sequential(
                role="secondary",
                secondaries=3,
                compliance=SequentialCompliancePolicy(alpha=0.05, family=True),
            )
        ),
        "guardrail": attempt(lambda: sequential(role="guardrail", preferred_direction="decrease")),
        "conversion": attempt(lambda: sequential("conversion", comparisons=2, null_lift=0.02)),
    }


# --------------------------------------------------------------------------------------
# missing.*: a result with a number missing, and the direct solver's refusal for the same
# --------------------------------------------------------------------------------------


def _missing(
    baseline: Any = mean_baseline,
    procedure: Any = sequential,
    *,
    lift: Any = LIFT,
    n: Any = N,
    design: Any = None,
    looks: Any = LOOKS,
) -> dict[str, Any]:
    """The supplied-effect answer keeps its power with a null companion; the direct solver refuses."""
    return {
        "power": power(n, lift, baseline, procedure, design, looks),
        "mde": mde(n, baseline, procedure, design, looks),
    }


@call(
    "missing.at_or_below_null_power",
    "a target at or below the boundary's own null crossing probability",
)
def missing_at_or_below_null_power() -> Any:
    def low() -> Any:
        return PowerDesign(power=0.005)

    return _missing(design=low) | {"size": size(design=low)}


@call("missing.unattainable", "no admissible effect reaches the target: a decrease, a bounded rate")
def missing_unattainable() -> Any:
    def less() -> Any:
        return sequential(alternative="less")

    return {
        "less,n=2": _missing(procedure=less, lift=-0.05, n=2),
        "less,n=50,noisy": _missing(lambda: Baseline(mean=1.0, var=1e4), less, lift=-0.05, n=50),
        "less,compliance=0.5,n=40": _missing(
            lambda: mean_baseline(compliance=0.5), less, lift=-0.05, n=40
        ),
        "conversion=0.9,n=20": _missing(
            lambda: conversion_baseline(0.9), lambda: sequential("conversion"), n=20
        ),
        "conversion=0.5,n=10": _missing(
            lambda: conversion_baseline(0.5), lambda: sequential("conversion"), n=10
        ),
        "conversion=0.8,allocation=0.999": _missing(
            lambda: conversion_baseline(0.8),
            lambda: sequential("conversion"),
            lift=0.25,
            design=lambda: PowerDesign(allocation=0.999),
        ),
    }


@call(
    "missing.unrepresentable",
    "the detectable effect exists but has no float64 relative lift, with and without compliance",
)
def missing_unrepresentable() -> Any:
    return {
        "var=1e300,n=2": _missing(lambda: Baseline(mean=1.0, var=1e300), n=2),
        "var=1e300,n=1000": _missing(lambda: Baseline(mean=1.0, var=1e300), n=1000),
        "mean=1e-300": _missing(lambda: Baseline(mean=1e-300, var=1.0)),
        "compliance=0.5": _missing(lambda: Baseline(mean=1.0, var=1e300, compliance=0.5), n=2),
        "greater": _missing(
            lambda: Baseline(mean=1.0, var=1e300), lambda: sequential(alternative="greater"), n=2
        ),
    }


@call(
    "missing.decrease_unrepresentable",
    "under partial compliance a decrease is detected only past the -100% floor",
)
def missing_decrease_unrepresentable() -> Any:
    def less() -> Any:
        return sequential(alternative="less")

    return {
        "compliance=0.1,n=400": _missing(
            lambda: mean_baseline(compliance=0.1), less, lift=-0.05, n=400
        ),
        "compliance=0.05,n=1000": _missing(
            lambda: mean_baseline(compliance=0.05), less, lift=-0.05, n=1000
        ),
        "compliance=0.5,n=2000,resolved": _missing(
            lambda: mean_baseline(compliance=0.5), less, lift=-0.05
        ),
    }


@call(
    "missing.numerical_resolution",
    "a target equal to the null's own crossing probability lies inside its enclosure",
)
def missing_numerical_resolution() -> Any:
    def at_null() -> Any:
        return PowerDesign(
            power=achieved_power(N, 0.0, mean_baseline(), sequential(), planned_looks=LOOKS).power
        )

    return _missing(design=at_null) | {"size": size(design=at_null)}


@call(
    "missing.target_at_a_power",
    "a target equal to a power the solver itself reports: the detectable effect, the size refusal",
)
def missing_target_at_a_power() -> Any:
    def reported(n: int, lift: float) -> Any:
        found = achieved_power(n, lift, mean_baseline(), sequential(), planned_looks=LOOKS)
        return PowerDesign(power=found.power)

    return {
        "mde,lift=0.05": mde(design=lambda: reported(N, 0.05)),
        "mde,lift=0.12": mde(design=lambda: reported(N, 0.12)),
        "power,lift=0.05": power(design=lambda: reported(N, 0.05)),
        "size,n=300,lift=0.3": size(0.3, design=lambda: reported(300, 0.3)),
    }


# --------------------------------------------------------------------------------------
# refuse.*: refusals, grouped
# --------------------------------------------------------------------------------------


@call(
    "refuse.declaration",
    "inference declarations planning cannot take: always_valid, a registration, a declared size, "
    "adjustments, segments, a registered runtime policy",
)
def refuse_declaration() -> Any:
    def standard(**spec: Any) -> Any:
        return ArmPlanningProcedure.standard(inference=InferenceSpec(**spec))

    return {
        "always_valid": attempt(lambda: standard(kind="always_valid")),
        "always_valid,baseline_rate": attempt(
            lambda: ArmPlanningProcedure.standard(
                "conversion", inference=InferenceSpec(kind="always_valid", baseline_rate=0.03)
            )
        ),
        "registration": attempt(
            lambda: standard(kind="asymptotic_mean", registration=scalar_registration())
        ),
        "expected_decision_sample_size": attempt(
            lambda: standard(kind="asymptotic_mean", expected_decision_sample_size=5000)
        ),
        "adjustments": attempt(
            lambda: standard(
                kind="asymptotic_mean",
                adjustments={
                    "revenue": PredeclaredAdjustment(coefficient=Fraction(1, 2), center=Fraction(3))
                },
            )
        ),
        "segments": attempt(
            lambda: standard(kind="asymptotic_mean", segments={"country": ("us", "ca")})
        ),
        "secondary,comparisons=2": attempt(
            lambda: sequential(role="secondary", secondaries=2, comparisons=2)
        ),
        "finite_sample": attempt(
            lambda: sequential("conversion", conversion_inference="finite_sample")
        ),
        "registered_policy": attempt(
            lambda: declared(inference=AsymptoticMean(registration=scalar_registration()))
        ),
        "e_bh_family": attempt(
            lambda: declared(
                decision=RelativeDecisionPolicy(
                    alternative="two-sided",
                    null_lift=0.0,
                    family=FamilyPolicy(kind="e_bh", axes=("metric",), nominal_alpha=0.05),
                ),
                family_expansion=PlanningFamilyExpansion(family_size=3),
            )
        ),
        "one_sided,alpha=0.5": attempt(lambda: sequential(alpha=0.5, alternative="greater")),
    }


@call(
    "refuse.unsupported",
    "designs sequential planning does not support: clusters, triggering, a prior, quantiles, "
    "percentile winsorization, an absolute scale",
)
def refuse_unsupported() -> Any:
    def clustered() -> Any:
        return mean_baseline(cluster_icc=0.05, avg_cluster_size=10.0)

    return {
        "clustered": trio(clustered, lambda: sequential(clustered=True)),
        "cluster_baseline,unit_procedure": power(baseline=clustered),
        "trigger_rate=0.5": trio(lambda: mean_baseline(trigger_rate=0.5)),
        "prior": trio(procedure=lambda: declared(prior_present=True)),
        "quantile": power(procedure=lambda: sequential("quantile")),
        "percentile_winsorization": trio(
            procedure=lambda: declared(
                metric=sequential().metric.model_copy(update={"winsorization": "percentile"})
            )
        ),
        "absolute_scale": power(procedure=lambda: sequential(value_scale="absolute")),
        "curve,trigger_rate=0.5": curve(
            n_per_arm=[N], target_power=[0.8], baseline=lambda: mean_baseline(trigger_rate=0.5)
        ),
        "curve,clustered": curve(
            n_per_arm=[N],
            relative_lift=[LIFT],
            baseline=clustered,
            procedure=lambda: sequential(clustered=True),
        ),
    }


@call(
    "refuse.values",
    "refused effects and sizes: a lift at the null or on the wrong side, outside the domain, "
    "a rate above one, a size below two",
)
def refuse_values() -> Any:
    def conversion() -> Any:
        return sequential("conversion")

    return {
        "lift=0": trio(lift=0.0),
        "lift=nan": trio(lift=math.nan),
        "lift=inf": power(N, math.inf),
        "lift=-1": trio(lift=-1.0),
        "lift=-0.999": power(N, -0.999),
        "rate=1": trio(lambda: conversion_baseline(0.8), conversion, lift=0.25, n=200),
        "rate>1": trio(lambda: conversion_baseline(0.8), conversion, lift=0.26, n=200),
        "n=1": _missing(n=1),
        "n=0": _missing(n=0),
        "n=-5": power(-5),
        "curve,n=1": curve(n_per_arm=[1, N], relative_lift=[LIFT]),
    }


@call(
    "refuse.size_search",
    "sizes the search cannot return: beyond 1024 times the fixed-horizon size, too small a lift, "
    "a target inside a size's enclosure",
)
def refuse_size_search() -> Any:
    return {
        "design_more": size(0.001, design=lambda: PowerDesign(power=0.03)),
        "sample_size_detecting": size(1e-200),
        "sample_size_detecting,mean=1e-300": size(baseline=lambda: Baseline(mean=1e-300, var=1.0)),
        "target_inside_enclosure,saturated": size(
            5.0, design=lambda: PowerDesign(power=math.nextafter(1.0, 0.0))
        ),
        "evaluation_budget": size(2.0, design=lambda: PowerDesign(allocation=0.999), looks=2),
    }


@call(
    "refuse.argument_types",
    "wrong argument types: planned_looks (checked under a fixed horizon too), n_per_arm, the "
    "lift, the procedure",
)
def refuse_argument_types() -> Any:
    out: dict[str, Any] = {}
    for looks in (0, -3, 2.0, True, "4"):
        out[f"looks={looks!r}"] = trio(looks=looks)
        out[f"looks={looks!r},fixed"] = power(procedure=None, looks=looks)
        out[f"looks={looks!r},curve"] = curve(
            n_per_arm=[N], relative_lift=[LIFT], planned_looks=looks
        )
    for n in (2000.0, True, "2000", None):
        out[f"n={n!r}"] = _missing(n=n)
    out["lift=Decimal"] = power(N, Decimal("0.05"))
    out["lift=Fraction"] = power(N, Fraction(1, 20))
    out["lift=str"] = power(N, "0.05")
    out["lift=None"] = power(N, None)
    out["procedure=str"] = trio(procedure=lambda: "sequential")
    out["procedure=InferenceSpec"] = power(procedure=lambda: InferenceSpec(kind="asymptotic_mean"))
    out["baseline=mapping"] = power(baseline={"mean": 20.0, "var": 400.0})
    out["baseline=Decimal"] = power(
        baseline=lambda: Baseline(mean=Decimal("20"), var=Decimal("400"))
    )
    out["baseline=None"] = power(baseline=None)
    return out


@call(
    "refuse.look_limits",
    "beyond the recursion's limits: 257 looks, looks packed below the walk's resolution",
)
def refuse_look_limits() -> Any:
    def lopsided() -> Any:
        return PowerDesign(allocation=0.999)

    def conversion() -> Any:
        return sequential("conversion")

    return {
        "looks=257,power": power(10_000, looks=257),
        "looks=300,n=300,power": power(300, 0.5, looks=300),
        "looks=300,n=300,mde": mde(300, looks=300),
        "looks=1000,n=80": power(80, 0.8, looks=1000),
        "work_limit_at_start": power(
            3200,
            0.249219,
            lambda: conversion_baseline(0.8),
            conversion,
            lambda: PowerDesign(allocation=0.9902),
            32,
        ),
        "node_floor": power(1500, 0.249, lambda: conversion_baseline(0.8), conversion, lopsided),
        "node_limit": power(1500, 0.2, lambda: conversion_baseline(0.8), conversion, lopsided),
        "alpha=1e-300": power(procedure=lambda: sequential(alpha=1e-300)),
    }


# --------------------------------------------------------------------------------------
# edge.*: numeric edges
# --------------------------------------------------------------------------------------


@call(
    "edge.scales",
    "the same coefficient of variation at scales near overflow and underflow, and a large offset",
)
def edge_scales() -> Any:
    out: dict[str, Any] = {}
    for mean, var in ((1e150, 1e300), (1e-150, 1e-300)):
        out[f"mean={mean},var={var}"] = trio(
            lambda mean=mean, var=var: Baseline(mean=mean, var=var)
        )
    offsets = ((1e8 + 1.0, 4.0), (1e16, 4.0))
    extremes = ((1e300, 1.0), (1.0, 1e-300), (5e-324, 5e-324), (1.7e308, 1.7e308), (1e300, 1e-300))
    for mean, var in offsets + extremes:
        out[f"mean={mean},var={var}"] = _missing(
            lambda mean=mean, var=var: Baseline(mean=mean, var=var)
        )
    out["mean=1e+300,var=1e-300"]["size"] = size(baseline=lambda: Baseline(mean=1e300, var=1e-300))
    return out


@call(
    "edge.neighbouring_floats",
    "neighbouring floats of the lift, the mean, the variance and the target",
)
def edge_neighbouring_floats() -> Any:
    out: dict[str, Any] = {}
    for name, lift in (("below", math.nextafter(LIFT, 0.0)), ("above", math.nextafter(LIFT, 1.0))):
        out[f"lift,{name}"] = power(N, lift)
    for name, mean in (("below", math.nextafter(20.0, 0.0)), ("above", math.nextafter(20.0, 30.0))):
        out[f"mean,{name}"] = trio(lambda mean=mean: Baseline(mean=mean, var=400.0))
    for name, var in (
        ("below", math.nextafter(400.0, 0.0)),
        ("above", math.nextafter(400.0, 500.0)),
    ):
        out[f"var,{name}"] = power(baseline=lambda var=var: Baseline(mean=20.0, var=var))
    for name, target in (("below", math.nextafter(0.8, 0.0)), ("above", math.nextafter(0.8, 1.0))):
        out[f"target,{name}"] = mde(design=lambda target=target: PowerDesign(power=target))
    out["lift=5e-324"] = power(N, 5e-324)
    out["lift=-5e-324,size"] = size(-5e-324)
    return out


@call(
    "edge.large_counts",
    "sizes at and above 2**53, where the control count passes through a float; a size no float holds",
)
def edge_large_counts() -> Any:
    out: dict[str, Any] = {}
    for n in (2**53 - 1, 2**53, 2**53 + 1, 2**53 + 2):
        out[f"n={n}"] = power(n, 1e-8)
    out["n=2**53+1,mde"] = mde(2**53 + 1)
    out["n=2**53+1,allocation=0.3"] = power(
        2**53 + 1, 1e-8, design=lambda: PowerDesign(allocation=0.3)
    )
    out["n=10**30"] = power(10**30, 1e-14)
    out["n=10**400"] = _missing(n=10**400)
    out["lift=1e-4,size"] = size(1e-4)
    return out


@call("edge.extreme_lifts", "lifts far from the null: a certain exit, a near-total decrease")
def edge_extreme_lifts() -> Any:
    return {
        "lift=1e6": trio(lift=1e6),
        "lift=1e308": power(N, 1e308),
        "lift=5": size(5.0),
        "lift=-0.9": trio(lift=-0.9),
        "lift=-0.999999,less": trio(
            procedure=lambda: sequential(alternative="less"), lift=-0.999999
        ),
    }


@call("edge.curve_order", "curve rows keep the input product order, duplicates included")
def edge_curve_order() -> Any:
    return {
        "power": curve(n_per_arm=[5000, 2000, 5000], relative_lift=[0.1, 0.05]),
        "mde": curve(n_per_arm=[N], target_power=[0.9, 0.8, 0.9]),
        "scalar": curve(n_per_arm=N, relative_lift=LIFT),
        "array": curve(n_per_arm=np.array([N, 5000]), relative_lift=np.array([LIFT])),
    }


# --------------------------------------------------------------------------------------
# curve.*: power_curve under a sequential procedure
# --------------------------------------------------------------------------------------


@call(
    "curve.workers",
    "a grid of four or more sequential points runs on threads; the answer does not depend on it",
)
def curve_workers() -> Any:
    sizes = [1000, 2000, 3000, 4000]
    out = {
        f"max_workers={workers}": curve(n_per_arm=sizes, relative_lift=LIFT, max_workers=workers)
        for workers in (None, 1, 2)
    }
    for workers in (0, -1, 2.0, True):
        out[f"max_workers={workers!r}"] = curve(
            n_per_arm=sizes, relative_lift=LIFT, max_workers=workers
        )
    return out


@call(
    "curve.procedures",
    "fixed and sequential procedures in one curve; units_per_week sets both durations",
)
def curve_procedures() -> Any:
    def procedures() -> Any:
        return [
            ArmPlanningProcedure.standard(),
            sequential(),
            sequential(alternative="greater"),
            sequential(role="secondary", secondaries=3),
        ]

    return {
        "power": curve(
            n_per_arm=[N, 5000], relative_lift=[LIFT], procedure=procedures, units_per_week=1000
        ),
        "mde": curve(
            n_per_arm=[N], target_power=[0.8], procedure=procedures, units_per_week=1234.5
        ),
        "design": curve(
            n_per_arm=[N],
            relative_lift=[LIFT],
            design=lambda: PowerDesign(power=0.9, allocation=0.3),
            units_per_week=1000,
        ),
        "units_per_week=0": curve(n_per_arm=[N], relative_lift=[LIFT], units_per_week=0),
        "neither": curve(n_per_arm=[N]),
        "both": curve(n_per_arm=[N], relative_lift=[LIFT], target_power=[0.8]),
    }


@call(
    "curve.missing_numbers",
    "a row whose companion effect is missing keeps a numeric null and its reason; a refused "
    "effect refuses the whole curve",
)
def curve_missing_numbers() -> Any:
    def low() -> Any:
        return PowerDesign(power=0.005)

    def less() -> Any:
        return sequential(alternative="less")

    return {
        "at_or_below_null_power": curve(n_per_arm=[N], relative_lift=[LIFT], design=low),
        "unattainable": curve(n_per_arm=[2, N], relative_lift=[-LIFT], procedure=less),
        "mde,unattainable": curve(n_per_arm=[2, N], target_power=[0.8], procedure=less),
        "mde,at_or_below_null_power": curve(n_per_arm=[N], target_power=[0.005, 0.8]),
    }


@call(
    "curve.refusals",
    "a curve's own argument checks under a sequential procedure, and joining two curves",
)
def curve_refusals() -> Any:
    def joined() -> Any:
        first = power_curve(
            n_per_arm=2,
            relative_lift=LIFT,
            baseline=mean_baseline(),
            procedure=sequential(),
            planned_looks=LOOKS,
        )
        second = first + first
        first += second
        return {"type": type(second).__name__, "rows": len(first)}

    out = {
        f"n_per_arm={n!r}": curve(n_per_arm=n, relative_lift=[LIFT])
        for n in ([2000.0], "2000", [], [[2, 3]], [True])
    }
    out["relative_lift=[]"] = curve(n_per_arm=[N], relative_lift=[])
    out["n_per_arm=2d"] = curve(n_per_arm=np.array([[2, 3]]), relative_lift=[LIFT])
    for units in (True, "1000", -1, math.inf, math.nan):
        out[f"units_per_week={units!r}"] = curve(
            n_per_arm=[N], relative_lift=[LIFT], units_per_week=units
        )
    out["joined"] = attempt(joined)
    return out


# --------------------------------------------------------------------------------------
# frames.*: dataframe libraries in and out
# --------------------------------------------------------------------------------------


@call("frames.curve_out", "a sequential curve as polars, pandas, pyarrow and plain rows")
def frames_curve_out() -> Any:
    arguments = {
        "n_per_arm": [N, 5000],
        "relative_lift": [LIFT],
        "design": lambda: PowerDesign(power=0.005),
        "units_per_week": 1000,
    }
    out = {backend: curve(backend, **arguments) for backend in ("polars", "pandas", "pyarrow")}

    def plain() -> Any:
        found = power_curve(
            n_per_arm=[N],
            target_power=[0.8],
            baseline=mean_baseline(),
            procedure=sequential(),
            planned_looks=LOOKS,
        )
        return {
            "rows": found.to_dicts(),
            "default_backend": type(found.to_frame()).__module__.split(".")[0],
            "first": found[0],
            "slice": type(found[:1]).__name__,
        }

    out["plain"] = attempt(plain)
    out["unknown_backend"] = curve("duckdb", n_per_arm=[N], relative_lift=[LIFT])
    return out


@call(
    "frames.baseline_in",
    "a pilot read by planning_baseline from polars, pandas and pyarrow, then sized sequentially",
)
def frames_baseline_in() -> Any:
    def planned(library: str) -> Any:
        experiment, reader = from_frame(
            pilot_frame(library),
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[MetricSpec(name="revenue", type="mean")],
        )
        with reader:
            baseline = planning_baseline(experiment, reader, "revenue")
        return {"baseline": baseline} | trio(baseline, n=200)

    return {
        library: attempt(lambda library=library: planned(library))
        for library in ("polars", "pandas", "pyarrow")
    }


# --------------------------------------------------------------------------------------
# sequence.*: what one call hands to the next
# --------------------------------------------------------------------------------------


@call(
    "sequence.size_then_replay",
    "size a plan, replay power and the detectable effect at that size, then one unit fewer and more",
)
def sequence_size_then_replay() -> Any:
    def steps() -> Any:
        baseline, procedure = mean_baseline(), sequential()
        sized = required_sample_size(0.3, baseline, procedure, planned_looks=LOOKS)
        n = sized.n_per_arm
        return {
            "1_size": sized,
            "2_power": achieved_power(n, 0.3, baseline, procedure, planned_looks=LOOKS),
            "3_mde": minimum_detectable_effect(n, baseline, procedure, planned_looks=LOOKS),
            "4_one_fewer": achieved_power(n - 1, 0.3, baseline, procedure, planned_looks=LOOKS),
            "5_one_more": achieved_power(n + 1, 0.3, baseline, procedure, planned_looks=LOOKS),
            "6_size_at_mde": required_sample_size(
                minimum_detectable_effect(n, baseline, procedure, planned_looks=LOOKS).mde_relative,
                baseline,
                procedure,
                planned_looks=LOOKS,
            ),
        }

    return attempt(steps)


@call(
    "sequence.declare_at_runtime",
    "size, declare the returned inference at runtime registration, read one look; the declared "
    "size cannot be planned again",
)
def sequence_declare_at_runtime() -> Any:
    def look(inference: Any) -> Any:
        experiment, reader = from_frame(
            revenue_frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
                allocation_scheme="independent",
            ),
            metrics=[MetricSpec(name="revenue", type="mean")],
            experiment_id="revenue-experiment",
            plan=AnalysisPlan(primary="revenue", inference=inference),
            exposure_date="enrolled_on",
        )
        with reader:
            row = run(experiment, reader).readout()[0]
            return {
                "stat_sig": attempt(row.stat_sig),
                "bounds": attempt(lambda: row.require_asymptotic_sequential_result().bounds),
                "pilot_from_this_source": attempt(
                    lambda: planning_baseline(experiment, reader, "revenue")
                ),
            }

    def steps() -> Any:
        sized = required_sample_size(
            0.1, Baseline(mean=10.0, var=4.0 / 3.0), sequential(), planned_looks=LOOKS
        )
        declared_inference = sized.inference_to_declare
        return {
            "1_size": sized,
            "2_declared": declared_inference,
            "2_declared_json": declared_inference.model_dump_json(),
            "2_restored_equal": InferenceSpec.model_validate_json(
                declared_inference.model_dump_json()
            )
            == declared_inference,
            "3_look": attempt(lambda: look(declared_inference)),
            "3_look_default_size": attempt(lambda: look(InferenceSpec(kind="asymptotic_mean"))),
            "4_planned_again": attempt(
                lambda: ArmPlanningProcedure.standard(inference=declared_inference)
            ),
            "4_result_json": sized.model_dump_json(),
        }

    return attempt(steps)


# --------------------------------------------------------------------------------------
# directed.*: one behaviour each, where the calls above see it once or not at all
# --------------------------------------------------------------------------------------


@call(
    "directed.size_cap",
    "either side of the 1,024-times cap of the size search, with a fixed-horizon seed of two per arm",
)
def directed_size_cap() -> Any:
    def low() -> Any:
        return PowerDesign(power=0.03)

    return {"inside": size(0.035, design=low), "beyond": size(0.028, design=low)}


@call(
    "directed.search_start",
    "a null below every effect partial compliance can express: the decreasing side is empty, the "
    "increasing side opens at its first admissible effect",
)
def directed_search_start() -> Any:
    def baseline() -> Any:
        return mean_baseline(compliance=0.3)

    return {
        "less": _missing(
            baseline, lambda: sequential(null_lift=-0.5, alternative="less"), lift=-0.05
        ),
        "first_effect_detected": _missing(baseline, lambda: sequential(null_lift=-0.5)),
        "first_effect_not_detected": _missing(baseline, lambda: sequential(null_lift=-0.5), n=50),
    }


@call(
    "directed.unresolved_effect",
    "a detectable effect left unresolved: below the quadrature's absolute error, with the control "
    "arm at its minimum, and at the power a bounded rate tops out at",
)
def directed_unresolved_effect() -> Any:
    def conversion() -> Any:
        return sequential("conversion")

    def top() -> Any:
        found = achieved_power(
            20, 0.25, conversion_baseline(0.8), conversion(), planned_looks=LOOKS
        )
        return PowerDesign(power=found.power)

    return {
        "alpha=1e-30,power=1e-20": mde(
            procedure=lambda: sequential(alpha=1e-30), design=lambda: PowerDesign(power=1e-20)
        ),
        "allocation=0.9999": _missing(design=lambda: PowerDesign(allocation=0.9999), looks=2),
        "rate_one_power": _missing(
            lambda: conversion_baseline(0.8), conversion, lift=0.25, n=20, design=top
        ),
    }


@call(
    "directed.unresolved_size",
    "tiny targets: a size left unresolved, and a size found whose power estimate then refuses",
)
def directed_unresolved_size() -> Any:
    return {
        "alpha=1e-300,power=1e-100": size(
            procedure=lambda: sequential(alpha=1e-300), design=lambda: PowerDesign(power=1e-100)
        ),
        "alpha=1e-30,power=1e-20": size(
            0.5, procedure=lambda: sequential(alpha=1e-30), design=lambda: PowerDesign(power=1e-20)
        ),
    }


@call(
    "directed.packed_looks",
    "a treated rate reaching one while the control arm stays at two: looks that may add nothing",
)
def directed_packed_looks() -> Any:
    return _missing(
        lambda: conversion_baseline(0.8),
        lambda: sequential("conversion"),
        lift=0.25,
        n=1500,
        design=lambda: PowerDesign(power=0.02, allocation=0.999),
        looks=2,
    )


@call(
    "directed.falling_power",
    "a decrease whose power rises and then falls: targets under and at its peak",
)
def directed_falling_power() -> Any:
    def less() -> Any:
        return sequential(alternative="less")

    def peak(share: float) -> Any:
        found = achieved_power(3, -0.67, mean_baseline(), less(), planned_looks=LOOKS)
        return PowerDesign(power=share * found.power)

    out = {f"lift={lift}": power(3, lift, procedure=less) for lift in (-0.5, -0.67, -0.99)}
    out["under_peak"] = mde(3, procedure=less, design=lambda: peak(0.999))
    out["at_peak"] = mde(3, procedure=less, design=lambda: peak(1.0))
    return out


@call(
    "directed.decrease_floor",
    "targets at and just above the power of a -100% complier effect: either side of the floor",
)
def directed_decrease_floor() -> Any:
    def baseline() -> Any:
        return mean_baseline(compliance=0.1)

    def less() -> Any:
        return sequential(alternative="less")

    def target(more: float) -> Any:
        last = math.nextafter(-1.0, 0.0)
        found = achieved_power(400, last, baseline(), less(), planned_looks=LOOKS)
        return PowerDesign(power=found.power + more)

    return {
        f"more={more}": mde(400, baseline, less, lambda more=more: target(more))
        for more in (-1e-12, 0.0, 1e-12)
    }


@call(
    "directed.segment_family_less",
    "a segment family of two planned for a decrease, whose members plan at alpha, not twice alpha",
)
def directed_segment_family_less() -> Any:
    def procedure() -> Any:
        return declared(
            analysis=sequential().analysis.model_copy(
                update={"view": "breakout", "segmented": True}
            ),
            decision=RelativeDecisionPolicy(
                alternative="less",
                null_lift=0.0,
                family=FamilyPolicy(kind="bonferroni", axes=("segment",), nominal_alpha=0.1),
            ),
            family_expansion=PlanningFamilyExpansion(family_size=2),
        )

    return _missing(procedure=procedure, lift=-0.1)


@call("directed.cuped_ratio", "CUPED credit on a ratio metric under a one-sided plan")
def directed_cuped_ratio() -> Any:
    return trio(
        lambda: Baseline.from_ratio(3.0, 2.0, 4.0, 1.0, 0.5, cuped_rho=0.5),
        lambda: sequential("ratio", alternative="greater"),
        lift=0.10,
    )


@call(
    "directed.size_straddle",
    "a one-sided target equal to the power of a size: the size search refuses at that size",
)
def directed_size_straddle() -> Any:
    def greater() -> Any:
        return sequential(alternative="greater")

    def reported() -> Any:
        found = achieved_power(150, 0.4, mean_baseline(), greater(), planned_looks=LOOKS)
        return PowerDesign(power=found.power)

    return size(0.4, procedure=greater, design=reported)


@call(
    "directed.look_limit",
    "256 looks are walked and meet the work limit; 257 meet the look limit without a walk",
)
def directed_look_limit() -> Any:
    return {f"looks={looks}": power(10_000, 0.1, looks=looks) for looks in (256, 257)}


@call("directed.fraction_order", "information fractions that repeat late or at the final look")
def directed_fraction_order() -> Any:
    return {
        "repeat_final": bounds([0.5, 1.0, 1.0], 0.03, 0.05, "upper"),
        "repeat_late": bounds([0.2, 0.6, 0.6], 0.03, 0.05, "upper"),
        "increasing": bounds([0.2, 0.6, 0.61], 0.03, 0.05, "upper"),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
