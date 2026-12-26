"""Numeric snapshot of the public behaviour of CUPED and CUPAC in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/cuped_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python cuped_old.py write <path.json>      record every call's public output
    python cuped_old.py compare <path>         recompute and print every difference; exit 1 if any
    python cuped_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: the estimators on dataframes (scalar CUPED, a frozen prediction as the covariate,
several and categorical covariates) and the saved CUPED evidence of a moments cube. The
warehouse routes (``from_definitions``, ``from_unit_day_artifact``) belong to another lane.

Only modules and names without a leading underscore are imported: ``increment``,
``increment.estimators``, ``increment.workflows``, ``increment.digest`` and the estimator
modules ``increment.estimation.armstats``, ``increment.estimation.cuped`` (with its ``cells``
and ``inference`` modules) and ``increment.estimation.diagnostics``.
Inputs are literal or seeded; nothing touches the network or a warehouse, and the only files
are moments cubes inside a temporary directory.

Groups: ``guide`` (the documented examples), ``scalar``, ``multi``, ``unavailable``,
``advisory``, ``refusal``, ``estimator`` (the estimator functions called directly),
``evidence`` (saved CUPED evidence), ``ingress``, ``backend``, ``edge``, ``combo`` (documented
combinations with other units), ``sequence`` (state carried between calls) and ``directed``.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import pickle
import random
import statistics
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

import increment
from increment import (
    AnalysisPlan,
    CupedCovariate,
    CupedCovariateBinding,
    Encouragement,
    ExclusionRestriction,
    InferenceSpec,
    Method,
    MethodSpec,
    MetricSpec,
    Randomized,
    UptakeSpec,
    from_frame,
    from_moments,
    run,
)
from increment.digest import canonical_json_bytes
from increment.estimation.armstats import ArmStats
from increment.estimation.cuped import (
    MISSING_CATEGORY,
    cuped_adjust,
    fit_cuped,
    fit_cuped_multicovariate,
    fit_ratio_cuped,
    pooled_theta,
)
from increment.estimation.cuped.cells import (
    categorical_cells,
    fit_categorical_cells,
    select_cell_arms,
)
from increment.estimation.cuped.inference import finalize_fit
from increment.estimation.diagnostics import (
    covariate_balance,
    covariate_balance_boundary,
    covariate_balance_crosses_boundary,
    multicovariate_balance,
)
from increment.workflows import export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
HALF = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads after binding a frame or a moments cube.
# --------------------------------------------------------------------------------------


def read(
    experiment: Any,
    reader: Any,
    *,
    backend: str = "polars",
    cells: bool = False,
    run_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record the readout, effects, decisions and metadata.

    ``then(experiment, reader, result)`` adds whatever else the call reads afterwards.
    """
    out: dict[str, Any] = {}
    try:
        result = run(experiment, reader, **dict(run_options or {}))
    except Exception as error:
        out["run"] = {"$raised": raised(error)}
        return out
    out["readout"] = attempt(lambda: result.readout().to_frame(backend=backend))
    out["effects"] = attempt(lambda: result.effects)
    out["decisions"] = attempt(lambda: result.decisions)
    out["metadata"] = attempt(lambda: result.metadata)
    if cells:
        out["cells"] = attempt(lambda: result.cells)
        out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader, result))
    return out


def analyze(frame: Any, *, reading: Mapping[str, Any] | None = None, **binding: Any) -> Any:
    """Bind a frame and read it; a refusal at binding is recorded under ``bind``."""
    try:
        experiment, reader = from_frame(frame, **binding)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


def summary(frame: Any, metrics: Any, *, reading: Mapping[str, Any] | None = None, **more: Any):
    """The usual unit-summary binding of this script's frames."""
    binding = {"shape": "summary", "unit": "user_id", "group": "variant", "control": C}
    binding.update(more)
    if "design" in binding:
        binding.pop("control")
    return analyze(frame, reading=reading, metrics=metrics, **binding)


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit rows. ``random.Random.random`` and ``NormalDist.inv_cdf`` are
# fixed algorithms, so the rows do not depend on the numpy version.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()
COUNTRIES = ("US", "CA", "GB")
DEVICES = ("web", "ios", "android")


def unit_columns(
    n: int,
    seed: int,
    *,
    arms: Sequence[str] = (C, T),
    shares: Sequence[float] | None = None,
    effects: Mapping[str, float] | None = None,
    slope: float = 0.8,
    noise: float = 1.0,
    covariate_shift: Mapping[str, float] | None = None,
) -> dict[str, list[Any]]:
    """One row per unit: outcomes, a ratio denominator, a conversion, covariates and categories.

    ``pre_revenue`` predicts ``revenue`` with ``slope``; ``pre_orders`` predicts ``orders``;
    ``country``, ``device`` and ``tenure`` are categories. ``covariate_shift`` adds a constant
    to one arm's ``pre_revenue`` after the outcome is drawn, which unbalances the covariate.
    """
    rng = random.Random(seed)
    shares = [1 / len(arms)] * len(arms) if shares is None else list(shares)
    effects = {T: 0.5} if effects is None else effects
    shift = dict(covariate_shift or {})
    out: dict[str, list[Any]] = {
        name: []
        for name in (
            "user_id",
            "variant",
            "revenue",
            "orders",
            "converted",
            "pre_revenue",
            "pre_orders",
            "country",
            "device",
            "tenure",
        )
    }
    for index in range(n):
        draw, arm = rng.random(), arms[-1]
        for label, share in zip(arms, np.cumsum(shares), strict=True):
            if draw < share:
                arm = label
                break
        pre = 20.0 + 6.0 * _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))
        pre_orders = 1 + int(rng.random() * 4)
        country = COUNTRIES[int(rng.random() * 3)]
        device = DEVICES[min(int(rng.random() * 2.5), 2)]
        tenure = "new" if rng.random() < 0.3 else "returning"
        eps = noise * _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))
        effect = effects.get(arm, 0.0)
        revenue = (
            5.0
            + slope * pre
            + {"US": 0.0, "CA": 2.0, "GB": -1.0}[country]
            + (1.5 if device == "ios" else 0.0)
            + effect
            + eps
        )
        orders = pre_orders + int(rng.random() * 3) + 1
        converted = int(rng.random() < 0.15 + 0.01 * (pre - 20.0) / 6.0 + 0.05 * (effect != 0.0))
        for name, value in (
            ("user_id", f"u{index:05d}"),
            ("variant", arm),
            ("revenue", revenue),
            ("orders", float(orders)),
            ("converted", converted),
            ("pre_revenue", pre + shift.get(arm, 0.0)),
            ("pre_orders", float(pre_orders)),
            ("country", country),
            ("device", device),
            ("tenure", tenure),
        ):
            out[name].append(value)
    return out


def units(n: int = 240, seed: int = 7, **options: Any) -> pl.DataFrame:
    return pl.DataFrame(unit_columns(n, seed, **options))


def with_nulls(
    frame: pl.DataFrame, column: str, every: int, *, offset: int = 0, only: str | None = None
) -> pl.DataFrame:
    """``column`` set to null on every ``every``-th row (of arm ``only`` when given)."""
    keep = (pl.int_range(pl.len()) % every != offset) | (
        pl.lit(False) if only is None else pl.col("variant") != only
    )
    return frame.with_columns(pl.when(keep).then(pl.col(column)).otherwise(None).alias(column))


PRE = CupedCovariate(name="pre_revenue", kind="continuous")
PRE_ORDERS = CupedCovariate(name="pre_orders", kind="continuous")
COUNTRY = CupedCovariate(name="country", kind="categorical")
DEVICE = CupedCovariate(name="device", kind="categorical")
TENURE = CupedCovariate(name="tenure", kind="categorical")
UNADJUSTED = Method.unadjusted(name="unadjusted")


def mean_metric(name: str = "revenue", **methods: Any) -> MetricSpec:
    return MetricSpec(name=name, type="mean", **methods)


def ratio_metric(**methods: Any) -> MetricSpec:
    return MetricSpec(
        name="revenue_per_order", type="ratio", numerator="revenue", denominator="orders", **methods
    )


def conversion_metric(**methods: Any) -> MetricSpec:
    return MetricSpec(name="converted", type="conversion", **methods)


def three_kinds(**methods: Any) -> list[MetricSpec]:
    return [mean_metric(**methods), ratio_metric(**methods), conversion_metric(**methods)]


# --------------------------------------------------------------------------------------
# guide.*: the examples of docs/guides/cuped.md, docs/guides/cupac.md and
# docs/reference/variance-reduction.md, as written there.
# --------------------------------------------------------------------------------------


@call("guide.cuped_dataframe", "cuped.md: unadjusted decision with scalar CUPED sensitivity")
def guide_cuped_dataframe():
    rng = np.random.default_rng(11)
    n = 20_000
    pre_revenue = rng.gamma(shape=2.0, scale=15.0, size=n)
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    noise = rng.normal(0, 10, size=n)
    revenue = 5.0 + 0.9 * pre_revenue + np.where(variant == "treatment", 0.6, 0.0) + noise
    df = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": variant,
            "revenue": revenue,
            "pre_revenue": pre_revenue,
        }
    )
    return analyze(
        df,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[
            MetricSpec(
                name="revenue",
                type="mean",
                sensitivity_methods=(
                    Method.cuped(
                        covariates=CupedCovariate(
                            name="pre_revenue", kind="continuous", missing="impute"
                        )
                    ),
                ),
            )
        ],
        reading={"run_options": {"decision_method": Method.unadjusted(name="unadjusted")}},
    )


def cupac_units() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
            "variant": ["control"] * 4 + ["treatment"] * 4,
            "revenue": [13.0, 18.2, 21.5, 24.3, 15.4, 19.6, 23.4, 26.2],
            "sessions": [2, 3, 4, 4, 2, 4, 3, 5],
            "prediction": [13.8, 17.9, 20.1, 24.5, 14.8, 19.3, 21.8, 25.3],
        }
    )


def cupac_binding(covariates: Any) -> dict[str, Any]:
    methods = {
        "decision_method": Method.unadjusted(name="unadjusted"),
        "sensitivity_methods": (Method.cuped(covariates=covariates),),
    }
    return {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "design": HALF,
        "metrics": [
            MetricSpec(name="revenue", type="mean", preferred_direction="increase", **methods),
            MetricSpec(
                name="revenue_per_session",
                type="ratio",
                numerator="revenue",
                denominator="sessions",
                **methods,
            ),
        ],
        "plan": AnalysisPlan(primary="revenue", secondaries=("revenue_per_session",)),
    }


@call("guide.cupac_dataframe", "cupac.md: a frozen prediction as the covariate, mean and ratio")
def guide_cupac_dataframe():
    prediction = CupedCovariate(name="prediction", kind="continuous", missing="refuse")
    return analyze(cupac_units(), reading={"cells": True}, **cupac_binding(prediction))


@call("guide.cupac_short_form", "cupac.md: covariates='prediction' is the short form")
def guide_cupac_short_form():
    return analyze(cupac_units(), **cupac_binding("prediction"))


@call("guide.cupac_missing_score", "cupac.md: a null and a NaN score under refuse and impute")
def guide_cupac_missing_score():
    out = {}
    for label, value in (("null", None), ("nan", float("nan"))):
        frame = cupac_units()
        frame["prediction"] = frame["prediction"].astype(object)
        frame.loc[2, "prediction"] = value
        frame["prediction"] = frame["prediction"].astype(float)
        for policy in ("refuse", "impute"):
            covariate = CupedCovariate(name="prediction", kind="continuous", missing=policy)
            out[f"{label}:{policy}"] = analyze(frame, **cupac_binding(covariate))
    return out


def comparison_frame() -> pl.DataFrame:
    rng = np.random.default_rng(21)
    n_per_arm = 80
    arm = np.repeat(["control", "variant_a", "variant_b"], n_per_arm)
    pre_period = rng.normal(size=3 * n_per_arm)
    effect = np.repeat([0.0, 0.4, 0.8], n_per_arm)
    outcome = 10 + effect + 0.9 * pre_period + rng.normal(0, 1, size=3 * n_per_arm)
    return pl.DataFrame(
        {
            "unit": [f"u{i}" for i in range(len(arm))],
            "arm": arm,
            "outcome": outcome,
            "pre_period": pre_period,
        }
    )


@call(
    "guide.compare_scalar_multicovariate",
    "variance-reduction.md: three arms, scalar CUPED decision and HC2/BM sensitivity",
)
def guide_compare_scalar_multicovariate():
    covariate = CupedCovariate(name="pre_period", kind="continuous")
    return analyze(
        comparison_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(
                name="outcome",
                decision_method=Method.cuped(covariates=covariate),
                sensitivity_methods=(
                    Method.cuped_multicovariate(name="hc2_bm", covariates=covariate),
                ),
            )
        ],
    )


@call(
    "guide.ratio_covariate_source",
    "variance-reduction.md: one covariate for both ratio components, missing='impute'",
)
def guide_ratio_covariate_source():
    frame = with_nulls(units(), "pre_revenue", 11).rename({"pre_revenue": "pre_revenue_per_order"})
    metric = MetricSpec(
        name="revenue_per_order",
        type="ratio",
        numerator="revenue",
        denominator="orders",
        decision_method=Method.cuped(
            covariates=CupedCovariate(
                name="pre_revenue_per_order", kind="continuous", missing="impute"
            )
        ),
    )
    return summary(frame, [metric])


def mixed_recipe_frame() -> pl.DataFrame:
    rng = np.random.default_rng(20261013)
    n = 4_000
    country = rng.choice(["US", "CA", "GB"], n, p=[0.55, 0.25, 0.20])
    device = rng.choice(["web", "ios", "android"], n, p=[0.45, 0.35, 0.20])
    new_user = np.where(rng.random(n) < 0.30, "new", "returning")
    pre_revenue = rng.gamma(2.2, 12.0, n)
    pre_revenue[rng.random(n) < 0.12] = np.nan
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    pre_for_outcomes = np.nan_to_num(pre_revenue, nan=np.nanmean(pre_revenue))
    country_effect = np.select([country == "CA", country == "GB"], [2.0, -1.0], default=0.0)
    device_effect = np.select([device == "ios", device == "android"], [1.5, -0.5], default=0.0)
    revenue = (
        4.0
        + 0.65 * pre_for_outcomes
        + country_effect
        + device_effect
        + 3.0 * (new_user == "new")
        + 1.8 * (variant == "treatment")
        + rng.normal(0, 9, n)
    )
    orders = np.maximum(
        2.0
        + 0.015 * pre_for_outcomes
        + 0.12 * (device == "ios")
        + 0.08 * (variant == "treatment")
        + rng.normal(0, 0.65, n),
        0.1,
    )
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": variant,
            "revenue": revenue,
            "orders": orders,
            "country": country,
            "device": device,
            "new_user": new_user,
            "pre_revenue": pre_revenue,
        }
    )


MIXED_RECIPE = [
    CupedCovariate(name="country", kind="categorical"),
    CupedCovariate(name="device", kind="categorical"),
    CupedCovariate(name="new_user", kind="categorical"),
    CupedCovariate(name="pre_revenue", kind="continuous", missing="impute-indicator"),
]


@call(
    "guide.mixed_covariate_recipe",
    "variance-reduction.md: three categories and an imputed pre-period value, mean and ratio",
)
def guide_mixed_covariate_recipe():
    return summary(
        mixed_recipe_frame(),
        [
            MetricSpec(name="revenue", type="mean"),
            MetricSpec(
                name="revenue_per_order", type="ratio", numerator="revenue", denominator="orders"
            ),
        ],
        reading={
            "run_options": {
                "decision_method": Method.unadjusted(name="unadjusted"),
                "sensitivity_methods": (
                    Method.cuped_multicovariate(name="linear", covariates=MIXED_RECIPE),
                ),
            }
        },
    )


def balanced_witness(copies: int) -> pl.DataFrame:
    """A balanced design of 40 units with the recipe's four covariates, repeated ``copies`` times."""
    rows = []
    for index in range(40 * copies):
        base = index % 40
        arm = T if base % 2 else C
        slot = base // 2
        country = COUNTRIES[slot % 3]
        device = DEVICES[(slot // 3) % 3]
        tenure = "new" if slot % 4 == 0 else "returning"
        pre = 10.0 + 3.0 * (slot % 5) + 0.7 * (slot % 7)
        rows.append(
            {
                "user_id": f"u{index:03d}",
                "variant": arm,
                "country": country,
                "device": device,
                "new_user": tenure,
                "pre_revenue": pre,
                "revenue": 4.0
                + 0.65 * pre
                + {"US": 0.0, "CA": 2.0, "GB": -1.0}[country]
                + (3.0 if tenure == "new" else 0.0)
                + (1.8 if arm == T else 0.0)
                + 0.9 * ((slot * 7 + (arm == T) * 3) % 11 - 5) / 5,
            }
        )
    return pl.DataFrame(rows)


@call(
    "guide.support_region_small_sample",
    "variance-reduction.md: 40 balanced units exceed the leverage-ratio cap; 80 units fit",
)
def guide_support_region_small_sample():
    method = Method.cuped_multicovariate(name="linear", covariates=MIXED_RECIPE)
    return {
        f"units:{40 * copies}": summary(
            balanced_witness(copies), [mean_metric(decision_method=method)]
        )
        for copies in (1, 2)
    }


@call(
    "guide.combine_scalar_and_mixed",
    "variance-reduction.md: one covariate declared on a scalar and on a mixed method",
)
def guide_combine_scalar_and_mixed():
    history = CupedCovariate(name="pre_revenue", kind="continuous")
    scalar = Method.cuped(covariates=history)
    mixed = Method.cuped_multicovariate(name="linear", covariates=history)
    return {
        "scalar_decides": summary(
            units(), [mean_metric(decision_method=scalar, sensitivity_methods=(mixed,))]
        ),
        "mixed_decides": summary(
            units(), [mean_metric(decision_method=mixed, sensitivity_methods=(scalar,))]
        ),
    }


# --------------------------------------------------------------------------------------
# scalar.*: Method.cuped on a unit summary; its declarations, roles and missing-value policies.
# --------------------------------------------------------------------------------------

CUPED = Method.cuped(covariates=PRE)


@call("scalar.metric_kinds", "scalar CUPED deciding a mean, a ratio and a conversion metric")
def scalar_metric_kinds():
    return summary(units(), three_kinds(decision_method=CUPED), reading={"cells": True})


@call("scalar.sensitivity_role", "unadjusted decides; scalar CUPED as each metric's sensitivity")
def scalar_sensitivity_role():
    return summary(units(), three_kinds(decision_method=UNADJUSTED, sensitivity_methods=(CUPED,)))


@call(
    "scalar.declaration_forms", "a string, a CupedCovariate, a binding, a list, MethodSpec, Method"
)
def scalar_declaration_forms():
    forms = {
        "string": lambda: Method.cuped(covariates="pre_revenue"),
        "covariate": lambda: Method.cuped(covariates=PRE),
        "binding": lambda: Method.cuped(
            covariates=CupedCovariateBinding(name="pre_revenue", kind="continuous")
        ),
        "list_of_one": lambda: Method.cuped(covariates=["pre_revenue"]),
        "tuple_of_one": lambda: Method.cuped(covariates=(PRE,)),
        "method_constructor": lambda: Method(
            name="cuped", variance_reduction="cuped", covariates=(PRE,)
        ),
        "method_spec": lambda: MethodSpec(
            name="cuped", variance_reduction="cuped", covariates=(PRE,)
        ),
        "mapping": lambda: {
            "name": "cuped",
            "variance_reduction": "cuped",
            "covariates": [{"name": "pre_revenue", "kind": "continuous"}],
        },
        "label": lambda: Method.cuped(covariates=PRE, name="adjusted"),
    }
    out = {}
    for label, build in forms.items():
        out[label] = attempt(
            lambda build=build: summary(units(), [mean_metric(decision_method=build())])
        )
    out["declared"] = {
        label: attempt(build) for label, build in forms.items() if label != "mapping"
    }
    return out


@call(
    "scalar.call_wide_override",
    "run(decision_method=, sensitivity_methods=) over per-metric bindings",
)
def scalar_call_wide_override():
    frame = units()
    bound = [
        mean_metric(decision_method=UNADJUSTED, sensitivity_methods=(CUPED,)),
        ratio_metric(),
    ]
    other = Method.cuped(covariates=PRE_ORDERS, name="orders_history")
    return {
        "per_metric_only": summary(frame, bound),
        "decision_override": summary(
            frame, bound, reading={"run_options": {"decision_method": CUPED}}
        ),
        "decision_override_other_label": summary(
            frame,
            bound,
            reading={
                "run_options": {"decision_method": Method.cuped(covariates=PRE, name="decide")}
            },
        ),
        "sensitivity_override": summary(
            frame, bound, reading={"run_options": {"sensitivity_methods": (other,)}}
        ),
        "both_overridden": summary(
            frame,
            bound,
            reading={"run_options": {"decision_method": other, "sensitivity_methods": (CUPED,)}},
        ),
        "sensitivities_emptied": summary(
            frame, bound, reading={"run_options": {"sensitivity_methods": ()}}
        ),
    }


@call(
    "scalar.covariate_per_method",
    "decision and sensitivity methods adjust with different covariates",
)
def scalar_covariate_per_method():
    other = Method.cuped(covariates=PRE_ORDERS, name="orders_history")
    return summary(
        units(),
        [
            mean_metric(decision_method=CUPED, sensitivity_methods=(other, UNADJUSTED)),
            ratio_metric(decision_method=other, sensitivity_methods=(CUPED,)),
        ],
    )


@call("scalar.three_arms", "three arms: each treatment is fitted with control as its own pair")
def scalar_three_arms():
    frame = units(
        360, 5, arms=(C, "variant_a", "variant_b"), effects={"variant_a": 0.4, "variant_b": 0.9}
    )
    return summary(frame, three_kinds(decision_method=CUPED, sensitivity_methods=(UNADJUSTED,)))


@call("scalar.unequal_allocation", "a 90/10 split with different slopes in the two arms")
def scalar_unequal_allocation():
    frame = units(400, 9, shares=(0.1, 0.9))
    frame = frame.with_columns(
        pl.when(pl.col("variant") == T)
        .then(pl.col("revenue") + 0.6 * (pl.col("pre_revenue") - 20.0))
        .otherwise(pl.col("revenue"))
        .alias("revenue")
    )
    design = Randomized(
        control_group=C, allocation={C: 0.1, T: 0.9}, allocation_scheme="independent"
    )
    return summary(
        frame,
        three_kinds(decision_method=CUPED, sensitivity_methods=(UNADJUSTED,)),
        design=design,
    )


@call(
    "scalar.plan_roles", "primary, secondary and guardrail roles with one-sided and margin readings"
)
def scalar_plan_roles():
    plan = AnalysisPlan(
        primary="revenue",
        secondaries=("revenue_per_order",),
        guardrails=(increment.ExperimentMetric(metric="converted", margin=0.2),),
    )
    return {
        "plan": attempt(
            lambda: summary(
                units(),
                [
                    MetricSpec(
                        name="revenue",
                        preferred_direction="increase",
                        decision_method=CUPED,
                        sensitivity_methods=(UNADJUSTED,),
                    ),
                    ratio_metric(decision_method=CUPED),
                    MetricSpec(
                        name="converted",
                        type="conversion",
                        preferred_direction="increase",
                        decision_method=CUPED,
                    ),
                ],
                design=HALF,
                plan=plan,
            )
        ),
        "one_sided": attempt(
            lambda: summary(
                units(),
                three_kinds(decision_method=CUPED),
                design=HALF,
                plan=AnalysisPlan(primary="revenue", alternative="greater", alpha=0.1),
            )
        ),
    }


MISSING_POLICIES = ("refuse", "zero", "impute", "impute-indicator")


@call(
    "scalar.missing_policy",
    "each missing-value policy on a covariate with nulls, for each metric kind",
)
def scalar_missing_policy():
    frame = with_nulls(units(), "pre_revenue", 9)
    out = {}
    for policy in MISSING_POLICIES:

        def one(policy: str = policy):
            covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
            return summary(
                frame,
                three_kinds(
                    decision_method=Method.cuped(covariates=covariate),
                    sensitivity_methods=(UNADJUSTED,),
                ),
            )

        out[policy] = attempt(one)
    return out


@call("scalar.missing_policy_complete_column", "each policy when no value is missing: the same fit")
def scalar_missing_policy_complete_column():
    out = {}
    for policy in MISSING_POLICIES:

        def one(policy: str = policy):
            covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
            return summary(
                units(), [mean_metric(decision_method=Method.cuped(covariates=covariate))]
            )

        out[policy] = attempt(one)
    return out


@call(
    "scalar.missing_nan_and_null",
    "NaN and null count alike; missing in one arm only; one missing value",
)
def scalar_missing_nan_and_null():
    base = units()
    nan = base.with_columns(
        pl.when(pl.int_range(pl.len()) % 9 != 0)
        .then(pl.col("pre_revenue"))
        .otherwise(float("nan"))
        .alias("pre_revenue")
    )
    frames = {
        "nan": nan,
        "null": with_nulls(base, "pre_revenue", 9),
        "treatment_only": with_nulls(base, "pre_revenue", 4, only=T),
        "one_value": with_nulls(base, "pre_revenue", 10_000),
    }
    out = {}
    for label, frame in frames.items():
        for policy in ("refuse", "zero", "impute"):
            covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
            out[f"{label}:{policy}"] = summary(
                frame, [mean_metric(decision_method=Method.cuped(covariates=covariate))]
            )
    return out


@call("scalar.missing_policy_per_method", "two methods share a column under different policies")
def scalar_missing_policy_per_method():
    frame = with_nulls(units(), "pre_revenue", 9)
    by_policy = {
        policy: Method.cuped(
            covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing=policy),
            name=f"cuped_{policy}",
        )
        for policy in ("refuse", "zero", "impute")
    }
    return summary(
        frame,
        [
            mean_metric(
                decision_method=by_policy["refuse"],
                sensitivity_methods=(by_policy["zero"], by_policy["impute"], UNADJUSTED),
            ),
            ratio_metric(
                decision_method=by_policy["impute"], sensitivity_methods=(by_policy["refuse"],)
            ),
        ],
    )


@call(
    "scalar.missing_outcome_and_covariate",
    "outcome missing='skip' with a missing covariate: the imputation population",
)
def scalar_missing_outcome_and_covariate():
    frame = with_nulls(with_nulls(units(), "pre_revenue", 9), "revenue", 7, offset=3)
    out = {}
    for policy in ("refuse", "zero", "impute"):
        covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
        for outcome in ("skip", "zero", "error"):

            def one(covariate: Any = covariate, outcome: str = outcome):
                return summary(
                    frame,
                    [
                        MetricSpec(
                            name="revenue",
                            missing=outcome,
                            decision_method=Method.cuped(covariates=covariate),
                            sensitivity_methods=(UNADJUSTED,),
                        )
                    ],
                )

            out[f"covariate:{policy}:outcome:{outcome}"] = attempt(one)
    return out


# --------------------------------------------------------------------------------------
# multi.*: Method.cuped_multicovariate on a unit summary; covariate kinds, missing-value
# policies and the hard support region.
# --------------------------------------------------------------------------------------


def multi(*covariates: Any, name: str = "linear") -> Method:
    return Method.cuped_multicovariate(name=name, covariates=list(covariates))


@call(
    "multi.metric_kinds",
    "one continuous and two categorical covariates on a mean, a ratio and a conversion",
)
def multi_metric_kinds():
    method = multi(PRE, COUNTRY, DEVICE)
    return summary(
        units(),
        three_kinds(decision_method=method, sensitivity_methods=(UNADJUSTED,)),
        reading={"cells": True},
    )


@call(
    "multi.covariate_sets",
    "continuous only, categorical only, two continuous, and all five covariates",
)
def multi_covariate_sets():
    sets = {
        "one_continuous": (PRE,),
        "two_continuous": (PRE, PRE_ORDERS),
        "one_categorical": (COUNTRY,),
        "three_categorical": (COUNTRY, DEVICE, TENURE),
        "all_five": (PRE, PRE_ORDERS, COUNTRY, DEVICE, TENURE),
        "all_five_reordered": (TENURE, DEVICE, COUNTRY, PRE_ORDERS, PRE),
    }
    frame = units()
    return {
        label: summary(
            frame,
            [
                mean_metric(decision_method=multi(*chosen)),
                ratio_metric(decision_method=multi(*chosen)),
            ],
        )
        for label, chosen in sets.items()
    }


@call(
    "multi.declaration_forms",
    "strings, a single covariate, MethodSpec-style constructor, and a label",
)
def multi_declaration_forms():
    forms = {
        "string": lambda: Method.cuped_multicovariate(covariates="pre_revenue"),
        "strings": lambda: Method.cuped_multicovariate(covariates=["pre_revenue", "pre_orders"]),
        "single": lambda: Method.cuped_multicovariate(covariates=COUNTRY),
        "mixed_list": lambda: Method.cuped_multicovariate(covariates=["pre_revenue", COUNTRY]),
        "constructor": lambda: Method(
            name="cuped_multicovariate",
            variance_reduction="cuped_multicovariate",
            covariates=(PRE, COUNTRY),
        ),
        "label": lambda: Method.cuped_multicovariate(covariates=[PRE], name="hc2"),
    }
    out = {}
    for label, build in forms.items():
        out[label] = attempt(
            lambda build=build: summary(units(), [mean_metric(decision_method=build())])
        )
    out["declared"] = {label: attempt(build) for label, build in forms.items()}
    return out


@call("multi.three_arms", "three arms are fitted together; each treatment is read against control")
def multi_three_arms():
    frame = units(
        360, 5, arms=(C, "variant_a", "variant_b"), effects={"variant_a": 0.4, "variant_b": 0.9}
    )
    method = multi(PRE, COUNTRY)
    return summary(frame, three_kinds(decision_method=method, sensitivity_methods=(CUPED,)))


@call("multi.two_mixed_methods", "two mixed methods with different covariate sets on one metric")
def multi_two_mixed_methods():
    return summary(
        units(),
        [
            mean_metric(
                decision_method=multi(PRE, name="history"),
                sensitivity_methods=(multi(COUNTRY, DEVICE, name="segments"), CUPED, UNADJUSTED),
            )
        ],
    )


@call(
    "multi.missing_policy", "each policy on a continuous and on a categorical covariate with nulls"
)
def multi_missing_policy():
    frame = with_nulls(with_nulls(units(), "pre_revenue", 9), "country", 8, offset=2)
    out = {}
    for policy in MISSING_POLICIES:
        for kind, column in (("continuous", "pre_revenue"), ("categorical", "country")):

            def one(policy: str = policy, kind: str = kind, column: str = column):
                covariate = CupedCovariate(name=column, kind=kind, missing=policy)
                return summary(
                    frame,
                    [
                        mean_metric(
                            decision_method=multi(covariate), sensitivity_methods=(UNADJUSTED,)
                        ),
                        ratio_metric(decision_method=multi(covariate)),
                    ],
                )

            out[f"{kind}:{policy}"] = attempt(one)
    return out


@call(
    "multi.missing_indicators",
    "shared and separate missingness indicators, an all-observed and a constant column",
)
def multi_missing_indicators():
    base = units()
    indicator = {
        name: CupedCovariate(name=name, kind="continuous", missing="impute-indicator")
        for name in ("pre_revenue", "pre_orders")
    }
    country = CupedCovariate(name="country", kind="categorical", missing="impute-indicator")
    same_rows = with_nulls(with_nulls(base, "pre_revenue", 9), "pre_orders", 9)
    other_rows = with_nulls(with_nulls(base, "pre_revenue", 9), "pre_orders", 7, offset=1)
    constant = base.with_columns(pl.lit(3.0).alias("pre_orders"), pl.lit("US").alias("country"))
    both = (indicator["pre_revenue"], indicator["pre_orders"])
    return {
        "shared_mask": summary(same_rows, [mean_metric(decision_method=multi(*both))]),
        "separate_masks": summary(other_rows, [mean_metric(decision_method=multi(*both))]),
        "no_missing_values": summary(base, [mean_metric(decision_method=multi(*both, country))]),
        "categorical_null_level": summary(
            with_nulls(base, "country", 8, offset=2),
            [mean_metric(decision_method=multi(country, PRE))],
        ),
        "constant_columns_dropped": summary(
            constant, [mean_metric(decision_method=multi(PRE, PRE_ORDERS, COUNTRY))]
        ),
        "only_constant_columns": summary(
            constant, [mean_metric(decision_method=multi(PRE_ORDERS, COUNTRY))]
        ),
    }


def small_design(per_arm: int, columns: int, seed: int = 3) -> pl.DataFrame:
    """``per_arm`` units in each arm with ``columns`` continuous covariates ``x0``, ``x1``, ..."""
    rng = random.Random(seed)
    rows = []
    for index in range(2 * per_arm):
        xs = [rng.random() for _ in range(columns)]
        rows.append(
            {
                "user_id": f"u{index:04d}",
                "variant": T if index % 2 else C,
                "revenue": 10.0 + sum(xs) + rng.random() + (0.5 if index % 2 else 0.0),
                "orders": 2.0 + rng.random(),
                **{f"x{k}": value for k, value in enumerate(xs)},
            }
        )
    return pl.DataFrame(rows)


def xs(columns: int) -> tuple[CupedCovariate, ...]:
    return tuple(CupedCovariate(name=f"x{k}", kind="continuous") for k in range(columns))


def even_design(per_arm: int, columns: int) -> pl.DataFrame:
    """``per_arm`` units in each arm; cosine covariates give every unit the same leverage."""
    rows = []
    for index in range(2 * per_arm):
        slot = index // 2
        values = [np.cos(2 * np.pi * (k + 1) * slot / per_arm) for k in range(columns)]
        rows.append(
            {
                "user_id": f"u{index:04d}",
                "variant": T if index % 2 else C,
                "revenue": 10.0
                + 0.5 * float(sum(values))
                + jitter(index)
                + (0.5 if index % 2 else 0.0),
                **{f"x{k}": float(value) for k, value in enumerate(values)},
            }
        )
    return pl.DataFrame(rows)


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


@call(
    "multi.support_leverage_ratio",
    "encoded columns over the smaller arm: 0.20 is inside, above it refuses",
)
def multi_support_leverage_ratio():
    return {
        f"columns:{columns}:per_arm:{per_arm}": summary(
            even_design(per_arm, columns), [mean_metric(decision_method=multi(*xs(columns)))]
        )
        for columns, per_arm in ((2, 10), (2, 9), (4, 20), (4, 19), (1, 5), (1, 4))
    }


def outlier_design(value: float) -> pl.DataFrame:
    """30 units per arm with one covariate; the first control unit sits at ``value``."""
    frame = small_design(30, 1, seed=11)
    return frame.with_columns(
        pl.when(pl.col("user_id") == "u0000").then(value).otherwise(pl.col("x0")).alias("x0")
    )


@call("multi.support_max_leverage", "one outlying unit: leverage just below and just above 0.45")
def multi_support_max_leverage():
    return {
        f"outlier:{value}": summary(
            outlier_design(value), [mean_metric(decision_method=multi(*xs(1)))]
        )
        for value in (2.0, 2.5, 2.6, 6.0, 1e6)
    }


def wide_design(columns: int, per_arm: int) -> pl.DataFrame:
    return small_design(per_arm, columns, seed=17)


def level_design(levels: int, per_level: int) -> pl.DataFrame:
    """Two arms; every level of ``segment`` has ``per_level`` units in each arm."""
    rng = random.Random(23)
    rows = []
    for index in range(2 * levels * per_level):
        level = (index // 2) % levels
        rows.append(
            {
                "user_id": f"u{index:05d}",
                "variant": T if index % 2 else C,
                "segment": f"s{level:03d}",
                "revenue": 10.0 + 0.01 * level + rng.random() + (0.5 if index % 2 else 0.0),
                "orders": 2.0 + rng.random(),
            }
        )
    return pl.DataFrame(rows)


SEGMENT = CupedCovariate(name="segment", kind="categorical")


@call(
    "multi.support_encoded_width",
    "203 encoded covariates are inside the width bound and 204 outside (both too wide for 110 units an arm)",
)
def multi_support_encoded_width():
    return {
        f"columns:{columns}": summary(
            wide_design(columns, 110), [mean_metric(decision_method=multi(*xs(columns)))]
        )
        for columns in (203, 204)
    }


@call(
    "multi.support_categorical_levels",
    "200 levels are inside the level bound and 201 outside (both too wide for two units a level)",
)
def multi_support_categorical_levels():
    return {
        f"levels:{levels}": summary(
            level_design(levels, 2), [mean_metric(decision_method=multi(SEGMENT))]
        )
        for levels in (200, 201)
    }


@call("multi.support_level_units", "a level needs two units in every arm: two fit, one refuses")
def multi_support_level_units():
    base = level_design(4, 6)

    def thin(keep: int) -> pl.DataFrame:
        """Level ``s000`` keeps ``keep`` control units; its other control units move to ``s001``."""
        position = pl.int_range(pl.len()).over("variant", "segment")
        move = (pl.col("segment") == "s000") & (pl.col("variant") == C) & (position >= keep)
        return base.with_columns(
            pl.when(move).then(pl.lit("s001")).otherwise(pl.col("segment")).alias("segment")
        )

    return {
        f"control_units_in_level:{keep}": summary(
            thin(keep),
            [mean_metric(decision_method=multi(SEGMENT), sensitivity_methods=(UNADJUSTED,))],
        )
        for keep in (2, 1, 0)
    }


def denominator_design(spike: float) -> pl.DataFrame:
    """25 units per arm; orders are 1 except four control units at ``spike``."""
    frame = small_design(25, 1, seed=29)
    position = pl.int_range(pl.len())
    return frame.with_columns(
        pl.when((pl.col("variant") == C) & (position < 8))
        .then(spike)
        .otherwise(1.0)
        .alias("orders")
    )


@call(
    "multi.support_ratio_denominator",
    "raw denominator relative standard error: below and above 0.15",
)
def multi_support_ratio_denominator():
    return {
        f"spike:{spike}": summary(
            denominator_design(spike),
            [
                ratio_metric(
                    decision_method=multi(*xs(1)),
                    sensitivity_methods=(UNADJUSTED, Method.cuped(covariates="x0")),
                )
            ],
        )
        for spike in (2.0, 3.5, 4.0, 40.0)
    }


@call(
    "multi.rank_and_degrees",
    "collinear columns, no residual degrees of freedom, a unit with leverage one",
)
def multi_rank_and_degrees():
    base = small_design(20, 2, seed=31)
    collinear = base.with_columns((2.0 * pl.col("x0") + 1.0).alias("x2"))
    summed = base.with_columns((pl.col("x0") + pl.col("x1")).alias("x2"))
    aligned = level_design(3, 6).with_columns(pl.col("segment").str.replace("s", "t").alias("twin"))
    lone = small_design(3, 1, seed=37).with_columns(
        pl.when(pl.col("user_id") == "u0000").then(1.0).otherwise(0.0).alias("x0")
    )
    tiny = small_design(3, 4, seed=41)
    return {
        "copy_of_a_column": summary(collinear, [mean_metric(decision_method=multi(*xs(3)))]),
        "sum_of_two_columns": summary(summed, [mean_metric(decision_method=multi(*xs(3)))]),
        "aligned_categories": summary(
            aligned,
            [
                mean_metric(
                    decision_method=multi(SEGMENT, CupedCovariate(name="twin", kind="categorical"))
                )
            ],
        ),
        "no_residual_degrees": summary(tiny, [mean_metric(decision_method=multi(*xs(4)))]),
        "one_residual_degree": summary(
            small_design(3, 3, seed=41), [mean_metric(decision_method=multi(*xs(3)))]
        ),
        "leverage_one": summary(lone, [mean_metric(decision_method=multi(*xs(1)))]),
        "two_units_per_arm": summary(
            small_design(2, 1, seed=43), [mean_metric(decision_method=multi(*xs(1)))]
        ),
        "one_unit_in_an_arm": summary(
            small_design(4, 1, seed=43).filter(
                (pl.col("variant") == T) | (pl.col("user_id") == "u0000")
            ),
            [mean_metric(decision_method=multi(*xs(1)), sensitivity_methods=(UNADJUSTED,))],
        ),
    }


# --------------------------------------------------------------------------------------
# unavailable.*: every way a CUPED row comes back with a number missing.
# --------------------------------------------------------------------------------------

BOTH = {"decision_method": CUPED, "sensitivity_methods": (multi(PRE), UNADJUSTED)}


@call(
    "unavailable.constant_covariate",
    "a covariate constant in every arm, in one arm, and equal to the outcome",
)
def unavailable_constant_covariate():
    base = units()
    constant = base.with_columns(pl.lit(4.0).alias("pre_revenue"))
    one_arm = base.with_columns(
        pl.when(pl.col("variant") == C)
        .then(4.0)
        .otherwise(pl.col("pre_revenue"))
        .alias("pre_revenue")
    )
    by_arm = base.with_columns(
        pl.when(pl.col("variant") == C).then(4.0).otherwise(5.0).alias("pre_revenue")
    )
    return {
        "every_arm": summary(constant, three_kinds(**BOTH)),
        "control_only": summary(one_arm, three_kinds(**BOTH)),
        "constant_within_each_arm": summary(by_arm, three_kinds(**BOTH)),
        "covariate_is_the_outcome": summary(
            base,
            [
                mean_metric(
                    decision_method=Method.cuped(covariates="revenue"),
                    sensitivity_methods=(multi("revenue"),),
                )
            ],
        ),
        "outcome_is_constant": summary(
            base.with_columns(pl.lit(3.0).alias("revenue")), [mean_metric(**BOTH)]
        ),
    }


@call(
    "unavailable.missing_covariate",
    "refuse with a missing value; impute with no observed value; one arm all missing",
)
def unavailable_missing_covariate():
    base = units()
    all_null = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("pre_revenue"))
    arm_null = base.with_columns(
        pl.when(pl.col("variant") == C)
        .then(None)
        .otherwise(pl.col("pre_revenue"))
        .alias("pre_revenue")
    )
    out = {}
    for label, frame in (("every_value", all_null), ("control_arm", arm_null)):
        for policy in ("refuse", "zero", "impute"):
            covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
            out[f"{label}:{policy}"] = summary(
                frame,
                [
                    mean_metric(
                        decision_method=Method.cuped(covariates=covariate),
                        sensitivity_methods=(UNADJUSTED,),
                    ),
                    ratio_metric(decision_method=Method.cuped(covariates=covariate)),
                ],
            )
        indicator = CupedCovariate(
            name="pre_revenue", kind="continuous", missing="impute-indicator"
        )
        out[f"{label}:impute-indicator"] = summary(
            frame,
            [mean_metric(decision_method=multi(indicator), sensitivity_methods=(UNADJUSTED,))],
        )
    return out


@call(
    "unavailable.nonpositive_means",
    "a negative outcome mean, a zero numerator, a non-positive denominator mean",
)
def unavailable_nonpositive_means():
    base = units()
    negative = base.with_columns((pl.col("revenue") - 40.0).alias("revenue"))
    zero_denominator = base.with_columns(
        pl.when(pl.col("variant") == T)
        .then(pl.col("orders") - 4.6)
        .otherwise(pl.col("orders"))
        .alias("orders")
    )
    control_denominator = base.with_columns(
        pl.when(pl.col("variant") == C)
        .then(-pl.col("orders"))
        .otherwise(pl.col("orders"))
        .alias("orders")
    )
    zero_numerator = base.with_columns(
        (pl.col("revenue") - pl.col("revenue").mean().over("variant")).alias("revenue")
    )
    return {
        "negative_outcome_mean": summary(negative, three_kinds(**BOTH)),
        "treatment_denominator_mean": summary(zero_denominator, [ratio_metric(**BOTH)]),
        "control_denominator_mean": summary(control_denominator, [ratio_metric(**BOTH)]),
        "numerator_mean_zero": summary(zero_numerator, [mean_metric(**BOTH), ratio_metric(**BOTH)]),
    }


@call(
    "unavailable.small_arms", "one and two units in an arm; an empty treatment arm; no conversions"
)
def unavailable_small_arms():
    base = units()
    position = pl.int_range(pl.len()).over("variant")
    out = {
        f"control_units:{keep}": summary(
            base.filter((pl.col("variant") == T) | (position < keep)), three_kinds(**BOTH)
        )
        for keep in (1, 2, 3)
    }
    out["no_conversions"] = summary(
        base.with_columns(pl.lit(0).alias("converted")), [conversion_metric(**BOTH)]
    )
    out["every_unit_converts"] = summary(
        base.with_columns(pl.lit(1).alias("converted")), [conversion_metric(**BOTH)]
    )
    return out


# --------------------------------------------------------------------------------------
# advisory.*: warnings and advisories that leave the estimate in place.
# --------------------------------------------------------------------------------------


def shifted(delta: float, columns: int = 1) -> pl.DataFrame:
    """``even_design(50, columns)`` with ``delta`` added to the treatment arm's ``x0``."""
    return even_design(50, columns).with_columns(
        pl.when(pl.col("variant") == T)
        .then(pl.col("x0") + delta)
        .otherwise(pl.col("x0"))
        .alias("x0")
    )


@call(
    "advisory.covariate_imbalance_threshold", "Welch and Hotelling p-values on each side of 0.001"
)
def advisory_covariate_imbalance_threshold():
    scalar = Method.cuped(covariates="x0")
    out = {}
    for delta in (0.0, 0.484, 0.485, 1.5):
        frame = shifted(delta).with_columns((2.0 + pl.col("x0").abs()).alias("orders"))
        out[f"shift:{delta}"] = summary(
            frame,
            [
                mean_metric(
                    decision_method=scalar, sensitivity_methods=(multi(*xs(1)), UNADJUSTED)
                ),
                MetricSpec(
                    name="revenue_per_order",
                    type="ratio",
                    numerator="revenue",
                    denominator="orders",
                    decision_method=scalar,
                    sensitivity_methods=(multi(*xs(1)),),
                ),
            ],
        )
    return out


@call(
    "advisory.covariate_imbalance_joint",
    "Hotelling over three encoded columns, a category and a missing indicator",
)
def advisory_covariate_imbalance_joint():
    base = units(400, 13)
    more_ios = base.with_columns(
        pl.when((pl.col("variant") == T) & (pl.int_range(pl.len()) % 3 == 0))
        .then(pl.lit("ios"))
        .otherwise(pl.col("device"))
        .alias("device")
    )
    lost = with_nulls(base, "pre_revenue", 3, only=T)
    indicator = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute-indicator")
    return {
        "three_columns": summary(shifted(0.8, 3), [mean_metric(decision_method=multi(*xs(3)))]),
        "three_columns_balanced": summary(
            shifted(0.0, 3), [mean_metric(decision_method=multi(*xs(3)))]
        ),
        "category_share": summary(more_ios, [mean_metric(decision_method=multi(DEVICE, PRE))]),
        "missing_indicator": summary(lost, [mean_metric(decision_method=multi(indicator))]),
    }


@call(
    "advisory.covariate_imbalance_three_arms", "one of two treatment arms has a shifted covariate"
)
def advisory_covariate_imbalance_three_arms():
    frame = units(
        450,
        19,
        arms=(C, "variant_a", "variant_b"),
        effects={"variant_a": 0.4},
        covariate_shift={"variant_b": 3.0},
    )
    return summary(frame, three_kinds(**BOTH))


@call(
    "advisory.imputation_warning",
    "impute and zero fills: the warning, its counts by arm, and none without missing values",
)
def advisory_imputation_warning():
    base = units()
    out = {}
    for label, frame in (
        ("both_arms", with_nulls(base, "pre_revenue", 9)),
        ("treatment_only", with_nulls(base, "pre_revenue", 4, only=T)),
        ("none_missing", base),
    ):
        for policy in ("impute", "zero"):
            covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
            metrics = [mean_metric(decision_method=Method.cuped(covariates=covariate))]
            out[f"{label}:{policy}"] = record(
                lambda frame=frame, metrics=metrics: summary(frame, metrics)
            )
    return out


@call("advisory.covariate_unused", "a declared covariate that no scalar CUPED method uses")
def advisory_covariate_unused():
    base = units()
    return {
        label: record(
            lambda metrics=metrics, options=options: summary(
                base, metrics, reading={"run_options": options}
            )
        )
        for label, metrics, options in (
            ("mixed_sensitivity_only", [mean_metric(sensitivity_methods=(multi(PRE),))], {}),
            ("mixed_decision", [mean_metric(decision_method=multi(PRE))], {}),
            ("scalar_sensitivity", [mean_metric(sensitivity_methods=(CUPED,))], {}),
            ("scalar_decision", [mean_metric(decision_method=CUPED)], {}),
            ("no_covariate", [mean_metric()], {}),
            (
                "sensitivities_emptied_at_run",
                [mean_metric(sensitivity_methods=(CUPED,))],
                {"sensitivity_methods": ()},
            ),
            (
                "ratio_and_conversion",
                [
                    ratio_metric(sensitivity_methods=(multi(PRE),)),
                    conversion_metric(sensitivity_methods=(multi(PRE),)),
                ],
                {},
            ),
        )
    }


@call(
    "advisory.mixed_fit_summary",
    "the fit advisory of a mixed method: leverage, width, drops and shared indicators",
)
def advisory_mixed_fit_summary():
    base = units()
    constant = base.with_columns(pl.lit(3.0).alias("pre_orders"))
    indicator = {
        name: CupedCovariate(name=name, kind="continuous", missing="impute-indicator")
        for name in ("pre_revenue", "pre_orders")
    }
    shared = with_nulls(with_nulls(base, "pre_revenue", 9), "pre_orders", 9)
    return {
        "structural_drop": record(
            lambda: summary(constant, [mean_metric(decision_method=multi(PRE, PRE_ORDERS))])
        ),
        "shared_indicator": record(
            lambda: summary(shared, [mean_metric(decision_method=multi(*indicator.values()))])
        ),
    }


# --------------------------------------------------------------------------------------
# refusal.*: requests refused when declared, when bound, or when run.
# --------------------------------------------------------------------------------------


def refusals(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    return {label: attempt(thunk) for label, thunk in cases.items()}


@call("refusal.declarations", "method and metric declarations that cannot be built")
def refusal_declarations():
    return refusals(
        {
            "scalar_without_covariate": lambda: mean_metric(decision_method=Method.cuped()),
            "scalar_two_covariates": lambda: Method.cuped(covariates=["pre_revenue", "pre_orders"]),
            "scalar_categorical": lambda: Method.cuped(covariates=COUNTRY),
            "scalar_impute_indicator": lambda: Method.cuped(
                covariates=CupedCovariate(
                    name="pre_revenue", kind="continuous", missing="impute-indicator"
                )
            ),
            "mixed_without_covariates": lambda: Method.cuped_multicovariate(covariates=[]),
            "mixed_none": lambda: Method.cuped_multicovariate(covariates=None),
            "mixed_duplicate_names": lambda: multi(PRE, PRE),
            "mixed_zero_policy": lambda: multi(
                CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
            ),
            "mixed_constructor_without_covariates": lambda: mean_metric(
                decision_method=Method(name="lin", variance_reduction="cuped_multicovariate")
            ),
            "name_cuped_without_reduction": lambda: Method(name="cuped"),
            "name_cuped_on_metric": lambda: mean_metric(
                decision_method=Method(name="cuped", variance_reduction="none")
            ),
            "name_multicovariate_with_scalar": lambda: Method(
                name="cuped_multicovariate", variance_reduction="cuped", covariates=(PRE,)
            ),
            "unadjusted_with_covariates": lambda: Method(name="plain", covariates=(PRE,)),
            "unknown_reduction": lambda: Method(
                name="m", variance_reduction="cupac", covariates=(PRE,)
            ),
            "covariate_unknown_kind": lambda: CupedCovariate(name="pre_revenue", kind="numeric"),
            "covariate_unknown_policy": lambda: CupedCovariate(
                name="pre_revenue", kind="continuous", missing="drop"
            ),
            "covariate_empty_name": lambda: CupedCovariate(name="", kind="continuous"),
            "covariate_without_kind": lambda: CupedCovariate(name="pre_revenue"),
            "covariate_extra_field": lambda: CupedCovariate(
                name="pre_revenue", kind="continuous", source="scores"
            ),
            "binding_without_source": lambda: CupedCovariateBinding(
                name="pre_revenue", kind="continuous"
            ),
            "binding_property_and_measure": lambda: CupedCovariateBinding(
                name="pre_revenue",
                kind="continuous",
                property="pre_revenue",
                measure={"fact": "revenue"},
            ),
            "binding_source_without_property": lambda: CupedCovariateBinding(
                name="pre_revenue", kind="continuous", source="scores"
            ),
            "method_spec_scalar_without_covariate": lambda: MethodSpec(
                name="cuped", variance_reduction="cuped"
            ),
            "method_spec_name_mismatch": lambda: MethodSpec(
                name="cuped", variance_reduction="none"
            ),
            "method_spec_mixed_without_covariates": lambda: MethodSpec(
                name="lin", variance_reduction="cuped_multicovariate"
            ),
            "method_spec_finite_sample": lambda: MethodSpec(
                name="cuped", variance_reduction="cuped", conversion_inference="finite_sample"
            ),
            "quantile_scalar": lambda: MetricSpec(
                name="revenue", type="quantile", quantile=0.5, decision_method=CUPED
            ),
            "quantile_mixed": lambda: MetricSpec(
                name="revenue", type="quantile", quantile=0.5, decision_method=multi(PRE)
            ),
            "retention_mixed": lambda: MetricSpec(
                name="converted", type="retention", threshold_days=7, decision_method=multi(PRE)
            ),
            "conversion_finite_sample": lambda: MetricSpec(
                name="converted",
                type="conversion",
                decision_method=Method(
                    name="cuped",
                    variance_reduction="cuped",
                    conversion_inference="finite_sample",
                    covariates=(PRE,),
                ),
            ),
            "two_methods_one_name": lambda: mean_metric(
                decision_method=CUPED, sensitivity_methods=(Method.cuped(covariates=PRE_ORDERS),)
            ),
            "scalar_and_mixed_one_method": lambda: mean_metric(
                decision_method=Method(
                    name="both", variance_reduction="cuped", covariates=(PRE, PRE_ORDERS)
                )
            ),
        }
    )


@call(
    "refusal.columns",
    "covariate columns that are absent, not numeric, reserved or of a conflicting kind",
)
def refusal_columns():
    base = units()
    dated = base.with_columns(
        (pl.date(2025, 1, 1) + pl.duration(days=pl.int_range(pl.len()) % 28)).alias("first_seen"),
        (pl.col("tenure") == "new").alias("is_new"),
        pl.col("pre_orders").cast(pl.Int64).alias("order_count"),
        pl.col("pre_orders").cast(pl.Int64).cast(pl.String).alias("order_text"),
        pl.col("pre_revenue").cast(pl.Float32).alias("pre32"),
        pl.col("pre_revenue").cast(pl.Decimal(scale=4)).alias("pre_decimal"),
    )

    def scalar(column: str) -> Callable[[], Any]:
        return lambda: summary(
            dated,
            [
                mean_metric(
                    decision_method=Method.cuped(covariates=column),
                    sensitivity_methods=(UNADJUSTED,),
                )
            ],
        )

    def mixed(column: str, kind: str) -> Callable[[], Any]:
        return lambda: summary(
            dated,
            [
                mean_metric(
                    decision_method=multi(CupedCovariate(name=column, kind=kind)),
                    sensitivity_methods=(UNADJUSTED,),
                )
            ],
        )

    return refusals(
        {
            "scalar_absent": scalar("nope"),
            "mixed_absent": mixed("nope", "categorical"),
            "scalar_text": scalar("country"),
            "scalar_date": scalar("first_seen"),
            "scalar_boolean": scalar("is_new"),
            "scalar_integer": scalar("order_count"),
            "scalar_float32": scalar("pre32"),
            "scalar_decimal": scalar("pre_decimal"),
            "scalar_numeric_text": scalar("order_text"),
            "scalar_unit_column": scalar("user_id"),
            "scalar_group_column": scalar("variant"),
            "scalar_outcome_column": scalar("revenue"),
            "scalar_denominator_column": lambda: summary(
                dated, [ratio_metric(decision_method=Method.cuped(covariates="orders"))]
            ),
            "mixed_continuous_text": mixed("country", "continuous"),
            "mixed_continuous_date": mixed("first_seen", "continuous"),
            "mixed_continuous_boolean": mixed("is_new", "continuous"),
            "mixed_continuous_integer": mixed("order_count", "continuous"),
            "mixed_categorical_integer": mixed("order_count", "categorical"),
            "mixed_categorical_boolean": mixed("is_new", "categorical"),
            "mixed_categorical_float": mixed("pre_revenue", "categorical"),
            "mixed_categorical_date": mixed("first_seen", "categorical"),
            "mixed_categorical_numeric_text": mixed("order_text", "categorical"),
            "mixed_group_column": mixed("variant", "categorical"),
            "mixed_unit_column": mixed("user_id", "categorical"),
            "kind_conflict_across_methods": lambda: summary(
                dated,
                [
                    mean_metric(
                        decision_method=multi(
                            CupedCovariate(name="order_text", kind="categorical")
                        ),
                        sensitivity_methods=(
                            multi(
                                CupedCovariate(name="order_text", kind="continuous"), name="other"
                            ),
                        ),
                    )
                ],
            ),
            "kind_conflict_across_metrics": lambda: summary(
                dated,
                [
                    mean_metric(
                        decision_method=multi(CupedCovariate(name="order_count", kind="continuous"))
                    ),
                    ratio_metric(
                        decision_method=multi(
                            CupedCovariate(name="order_count", kind="categorical")
                        )
                    ),
                ],
            ),
        }
    )


@call(
    "refusal.values",
    "covariate values that cannot be used: infinities, text in a numeric column, huge magnitudes",
)
def refusal_values():
    base = units()
    first = pl.int_range(pl.len()) == 3

    def put(value: float) -> pl.DataFrame:
        return base.with_columns(
            pl.when(first).then(value).otherwise(pl.col("pre_revenue")).alias("pre_revenue")
        )

    return {
        label: summary(put(value), [mean_metric(**BOTH), ratio_metric(decision_method=CUPED)])
        for label, value in (
            ("positive_infinity", float("inf")),
            ("negative_infinity", float("-inf")),
            ("largest_float", 1.7976931348623157e308),
            ("square_overflows", 1e200),
            ("tiny", 5e-324),
        )
    }


@call(
    "refusal.unsupported_options", "designs and options that scalar or mixed CUPED does not support"
)
def refusal_unsupported_options():
    base = units().with_columns(
        pl.col("country").alias("store"),
        (pl.int_range(pl.len()) % 2).alias("took"),
        (pl.int_range(pl.len()) % 14).alias("enrolled_on"),
    )
    encouragement = Encouragement(
        control_group=C,
        uptake=UptakeSpec(fact="took"),
        exclusion_restriction=ExclusionRestriction(justification="only through uptake"),
    )
    percentile = increment.Winsorization(upper_percentile=0.95)
    fixed = increment.Winsorization(upper_value=25.0)

    def sequential(kind: str, method: Method, **spec: Any) -> Callable[[], Any]:
        always_valid = kind == "always_valid"
        metric = conversion_metric if always_valid else mean_metric
        return lambda: summary(
            base,
            [metric(decision_method=method)],
            design=HALF,
            plan=AnalysisPlan(
                primary="converted" if always_valid else "revenue",
                inference=InferenceSpec(kind=kind, **spec),
            ),
            experiment_id="exp",
            exposure_date="enrolled_on",
        )

    return refusals(
        {
            "cluster_scalar": lambda: summary(
                base, [mean_metric(decision_method=CUPED)], cluster="store"
            ),
            "cluster_mixed": lambda: summary(
                base, [mean_metric(decision_method=multi(PRE))], cluster="store"
            ),
            "cluster_scalar_sensitivity": lambda: summary(
                base, [mean_metric(sensitivity_methods=(CUPED,))], cluster="store"
            ),
            "cluster_covariate_is_cluster": lambda: summary(
                base.with_columns(pl.col("pre_orders").alias("cluster_id")),
                [mean_metric(decision_method=Method.cuped(covariates="cluster_id"))],
            ),
            "winsor_percentile_scalar": lambda: summary(
                base, [MetricSpec(name="revenue", winsorization=percentile, decision_method=CUPED)]
            ),
            "winsor_percentile_mixed": lambda: summary(
                base,
                [MetricSpec(name="revenue", winsorization=percentile, decision_method=multi(PRE))],
            ),
            "winsor_fixed_scalar_and_mixed": lambda: summary(
                base,
                [MetricSpec(name="revenue", winsorization=fixed, **BOTH)],
            ),
            "encouragement_mixed": lambda: summary(
                base, [mean_metric(decision_method=multi(PRE))], design=encouragement
            ),
            "encouragement_mixed_sensitivity": lambda: summary(
                base,
                [mean_metric(decision_method=CUPED, sensitivity_methods=(multi(PRE),))],
                design=encouragement,
            ),
            "encouragement_cluster_scalar": lambda: summary(
                base, [mean_metric(decision_method=CUPED)], design=encouragement, cluster="store"
            ),
            "always_valid_scalar": sequential("always_valid", CUPED),
            "always_valid_scalar_baseline": sequential("always_valid", CUPED, baseline_rate=0.15),
            "always_valid_mixed": sequential("always_valid", multi(PRE)),
            "asymptotic_mean_mixed": sequential("asymptotic_mean", multi(PRE)),
            "observational_scalar": lambda: summary(
                base,
                [mean_metric(decision_method=CUPED)],
                design=increment.Observational(
                    control_group=C, adjustment=increment.AdjustmentSet(covariates=("pre_orders",))
                ),
            ),
            "observational_mixed": lambda: summary(
                base,
                [mean_metric(decision_method=multi(PRE))],
                design=increment.Observational(
                    control_group=C, adjustment=increment.AdjustmentSet(covariates=("pre_orders",))
                ),
            ),
            "triggered_population": lambda: summary(
                base, three_kinds(**BOTH), reading={"run_options": {"population": "triggered"}}
            ),
            "estimand_late_without_design": lambda: summary(
                base,
                [mean_metric(decision_method=CUPED)],
                reading={"run_options": {"estimands": ("late",)}},
            ),
            "value_scale_absolute": lambda: summary(
                base,
                three_kinds(**BOTH),
                reading={
                    "run_options": {
                        "value_scale": {
                            "revenue": "absolute",
                            "revenue_per_order": "absolute",
                            "converted": "absolute",
                        }
                    }
                },
            ),
        }
    )


@call("refusal.argument_types", "wrong argument types for covariates and methods")
def refusal_argument_types():
    base = units()
    return refusals(
        {
            "covariates_integer": lambda: Method.cuped(covariates=3),
            "covariates_mapping": lambda: Method.cuped(
                covariates={"name": "pre_revenue", "kind": "continuous"}
            ),
            "covariates_list_of_integers": lambda: Method.cuped_multicovariate(covariates=[1, 2]),
            "covariates_bytes": lambda: Method.cuped(covariates=b"pre_revenue"),
            "covariate_name_integer": lambda: CupedCovariate(name=7, kind="continuous"),
            "covariate_positional": lambda: CupedCovariate("pre_revenue", "continuous"),
            "method_name_integer": lambda: Method.cuped(covariates=PRE, name=5),
            "method_name_empty": lambda: Method.cuped(covariates=PRE, name=""),
            "decision_method_string": lambda: mean_metric(decision_method="cuped"),
            "sensitivity_methods_single": lambda: mean_metric(sensitivity_methods=CUPED),
            "sensitivity_methods_strings": lambda: mean_metric(sensitivity_methods=("cuped",)),
            "run_decision_method_string": lambda: summary(
                base, [mean_metric()], reading={"run_options": {"decision_method": "cuped"}}
            ),
            "run_sensitivity_methods_single": lambda: summary(
                base, [mean_metric()], reading={"run_options": {"sensitivity_methods": CUPED}}
            ),
            "run_decision_method_none": lambda: summary(
                base,
                [mean_metric(decision_method=CUPED)],
                reading={"run_options": {"decision_method": None}},
            ),
            "metrics_mapping_with_method": lambda: summary(base, {"revenue": "cuped"}),
        }
    )


# --------------------------------------------------------------------------------------
# estimator.*: the estimator functions of ``increment.estimation.cuped`` called directly on
# per-arm moments or per-unit arrays.
# --------------------------------------------------------------------------------------


def arm_stats(
    group: str,
    y: Sequence[float],
    x: Sequence[float] | None = None,
    den: Sequence[float] | None = None,
    **overrides: Any,
) -> ArmStats:
    """An arm's centered moments from per-unit values, each centered on its rounded mean."""
    n = len(y)

    def centre(values: Sequence[float]) -> tuple[float, list[float]]:
        ref = math.fsum(float(v) for v in values) / n
        return ref, [float(v) - ref for v in values]

    def dot(a: Sequence[float], b: Sequence[float]) -> float:
        return math.fsum(p * q for p, q in zip(a, b, strict=True))

    ref_y, cy = centre(y)
    fields: dict[str, Any] = {
        "study_id": "direct",
        "metric": "m",
        "group_id": group,
        "n": n,
        "ref_y": ref_y,
        "cy1": math.fsum(cy),
        "cy2": dot(cy, cy),
    }
    cx: list[float] | None = None
    if x is not None:
        ref_x, cx = centre(x)
        fields.update(
            ref_x=ref_x, cx1=math.fsum(cx), cx2=dot(cx, cx), cxy=dot(cx, cy), x_role="covariate"
        )
    if den is not None:
        ref_den, cd = centre(den)
        fields.update(
            ref_den=ref_den,
            cden1=math.fsum(cd),
            cden2=dot(cd, cd),
            cden3=math.fsum(v**3 for v in cd),
            cyden=dot(cy, cd),
        )
        if cx is not None:
            fields["cxden"] = dot(cx, cd)
    fields.update(overrides)
    return ArmStats(**fields)


def direct_arms(frame: pl.DataFrame, *, covariate: str | None = "pre_revenue", ratio: bool = False):
    """Per-arm moments of a unit frame, control first."""
    out = []
    for arm in sorted(frame["variant"].unique().to_list()):
        part = frame.filter(pl.col("variant") == arm)
        out.append(
            arm_stats(
                arm,
                part["revenue"].to_list(),
                None if covariate is None else part[covariate].to_list(),
                part["orders"].to_list() if ratio else None,
            )
        )
    return out


def scalar_view(arms: list[ArmStats]) -> dict[str, Any]:
    fit = fit_cuped(arms)
    control, others = arms[0], arms[1:]
    out: dict[str, Any] = {
        "theta": fit.theta,
        "mean_x_pooled": fit.mean_x_pooled,
        "exact_mean_x_pooled": fit.exact_mean_x_pooled,
        "pooled_theta": pooled_theta(arms),
        "adjust": fit.adjust(),
        "cuped_adjust": cuped_adjust(arms),
        "adjusted_mean": [fit.adjusted_mean(arm) for arm in arms],
        "adjusted_mean_se": [attempt(lambda arm=arm: fit.adjusted_mean_se(arm)) for arm in arms],
        "residual_var_at_zero": [fit.residual_var(arm, 0.0) for arm in arms],
        "residual_var_at_half_theta": [fit.residual_var(arm, fit.theta / 2) for arm in arms],
    }
    for arm in others:
        out[f"adjusted_contrast:{arm.group_id}"] = fit.adjusted_contrast(arm, control)
    if len(arms) == 2:
        treatment = others[0]
        out["contrast_slopes_absolute"] = fit.contrast_slopes(treatment, control, 1.0, -1.0)
        out["contrast_slopes_log"] = attempt(
            lambda: fit.contrast_slopes(
                treatment,
                control,
                1.0 / fit.adjusted_mean(treatment),
                -1.0 / fit.adjusted_mean(control),
            )
        )
    return out


def ratio_view(arms: list[ArmStats]) -> dict[str, Any]:
    fit = fit_ratio_cuped(arms)
    control, treatment = arms[0], arms[1]
    return {
        "theta_numerator": fit.numerator.theta,
        "theta_denominator": fit.denominator.theta,
        "mean_x_pooled": fit.numerator.mean_x_pooled,
        "adjusted_components": [fit.adjusted_components(arm) for arm in arms],
        "exact_adjusted_components": [fit.exact_adjusted_components(arm) for arm in arms],
        "denominator_precision": [
            attempt(lambda arm=arm: fit.denominator_precision(arm)) for arm in arms
        ],
        "at_fitted_slopes": [attempt(lambda arm=arm: fit.at_fitted_slopes(arm)) for arm in arms],
        "relative_moments": attempt(lambda: fit.relative_moments(treatment, control)),
        "absolute_moments": attempt(lambda: fit.absolute_moments(treatment, control)),
        "adjusted_absolute_contrast": attempt(
            lambda: fit.adjusted_absolute_contrast(treatment, control)
        ),
    }


@call(
    "estimator.scalar_fit",
    "fit_cuped, pooled_theta and cuped_adjust on two arms, unequal arms and three arms",
)
def estimator_scalar_fit():
    return {
        "two_arms": attempt(lambda: scalar_view(direct_arms(units()))),
        "unequal_arms": attempt(lambda: scalar_view(direct_arms(units(400, 9, shares=(0.1, 0.9))))),
        "three_arms": attempt(
            lambda: scalar_view(direct_arms(units(360, 5, arms=(C, "variant_a", "variant_b"))))
        ),
        "covariate_constant_in_control": attempt(
            lambda: scalar_view(
                direct_arms(
                    units().with_columns(
                        pl.when(pl.col("variant") == C)
                        .then(4.0)
                        .otherwise(pl.col("pre_revenue"))
                        .alias("pre_revenue")
                    )
                )
            )
        ),
        "eight_units": attempt(
            lambda: scalar_view(
                [
                    arm_stats(C, [13.0, 18.2, 21.5, 24.3], [13.8, 17.9, 20.1, 24.5]),
                    arm_stats(T, [15.4, 19.6, 23.4, 26.2], [14.8, 19.3, 21.8, 25.3]),
                ]
            )
        ),
    }


@call(
    "estimator.ratio_fit",
    "fit_ratio_cuped: two slopes, adjusted components and the projected moments",
)
def estimator_ratio_fit():
    zero = units(40, 3).with_columns(
        pl.when(pl.col("variant") == T).then(0.0).otherwise(pl.col("revenue")).alias("revenue"),
        ((pl.int_range(pl.len()).over("variant") % 5).cast(pl.Float64)).alias("pre_revenue"),
    )
    position = pl.int_range(pl.len()).over("variant")
    balanced_zero = pl.concat(
        [zero.filter((pl.col("variant") == arm) & (position < 15)) for arm in (C, T)]
    )
    return {
        "two_arms": attempt(lambda: ratio_view(direct_arms(units(), ratio=True))),
        "unequal_arms": attempt(
            lambda: ratio_view(direct_arms(units(400, 9, shares=(0.1, 0.9)), ratio=True))
        ),
        "treatment_numerator_zero": attempt(
            lambda: ratio_view(direct_arms(balanced_zero, ratio=True))
        ),
        "eight_units": attempt(
            lambda: ratio_view(
                [
                    arm_stats(C, [13.0, 18.2, 21.5, 24.3], [13.8, 17.9, 20.1, 24.5], [2, 3, 4, 4]),
                    arm_stats(T, [15.4, 19.6, 23.4, 26.2], [14.8, 19.3, 21.8, 25.3], [2, 4, 3, 5]),
                ]
            )
        ),
    }


@call(
    "estimator.scalar_refusals",
    "moments the scalar fits refuse: too few arms, no covariate, impossible moments",
)
def estimator_scalar_refusals():
    y = [1.0, 2.0, 4.0, 7.0]
    x = [1.0, 3.0, 2.0, 5.0]
    den = [2.0, 2.0, 3.0, 4.0]
    good = arm_stats(C, y, x, den)
    other = arm_stats(T, [2.0, 2.5, 5.0, 8.0], [1.5, 2.0, 2.5, 6.0], [2.0, 3.0, 3.0, 5.0])
    flat = arm_stats(T, [2.0, 2.5, 5.0, 8.0], [3.0, 3.0, 3.0, 3.0], [2.0, 3.0, 3.0, 5.0])
    flat_control = arm_stats(C, y, [3.0, 3.0, 3.0, 3.0], den)
    return refusals(
        {
            "one_arm": lambda: fit_cuped([good]),
            "no_arms": lambda: fit_cuped([]),
            "pooled_theta_one_arm": lambda: pooled_theta([good]),
            "cuped_adjust_one_arm": lambda: cuped_adjust([good]),
            "no_covariate_moments": lambda: fit_cuped([arm_stats(C, y), other]),
            "ratio_no_covariate_moments": lambda: fit_ratio_cuped(
                [arm_stats(C, y, None, den), other]
            ),
            "zero_variance_every_arm": lambda: fit_cuped([flat_control, flat]),
            "zero_variance_one_arm": lambda: scalar_view([good, flat]),
            "cross_moment_beyond_cauchy_schwarz": lambda: fit_cuped(
                [arm_stats(C, y, x, cxy=100.0), other]
            ),
            "opposite_impossible_cross_moments": lambda: fit_cuped(
                [arm_stats(C, y, x, cxy=100.0), arm_stats(T, y, x, cxy=-100.0)]
            ),
            "negative_covariate_scatter": lambda: fit_cuped([arm_stats(C, y, x, cx2=-1.0), other]),
            "non_finite_cross_moment": lambda: fit_cuped(
                [arm_stats(C, y, x, cxy=float("inf")), other]
            ),
            "nan_covariate_scatter": lambda: fit_cuped(
                [arm_stats(C, y, x, cx2=float("nan")), other]
            ),
            "partial_covariate_family": lambda: fit_cuped([arm_stats(C, y, x, cxy=None), other]),
            "ratio_without_denominator_cross": lambda: fit_ratio_cuped(
                [arm_stats(C, y, x, den, cxden=None), other]
            ),
            "ratio_other_x_role": lambda: fit_ratio_cuped(
                [arm_stats(C, y, x, den, x_role="uptake"), other]
            ),
            "ratio_no_denominator": lambda: fit_ratio_cuped(
                [arm_stats(C, y, x), arm_stats(T, y, x)]
            ),
            "ratio_denominator_cross_beyond_cauchy_schwarz": lambda: fit_ratio_cuped(
                [arm_stats(C, y, x, den, cxden=100.0), other]
            ),
            "ratio_nonpositive_denominator": lambda: ratio_view(
                [arm_stats(C, y, x, [-2.0, -2.0, -3.0, -4.0]), other]
            ),
            "residual_variance_overflows": lambda: scalar_view(
                [
                    arm_stats(C, [0.0, 1e154, -1e154, 2e154], [0.0, 1e-154, -1e-154, 2e-154]),
                    arm_stats(T, [0.0, 2e154, -1e154, 1e154], [0.0, 2e-154, -1e-154, 1e-154]),
                ]
            ),
            "slope_overflows": lambda: scalar_view(
                [
                    arm_stats(C, [0.0, 1e160, -1e160, 2e160], [0.0, 1e-160, -1e-160, 2e-160]),
                    arm_stats(T, [0.0, 2e160, -1e160, 1e160], [0.0, 2e-160, -1e-160, 1e-160]),
                ]
            ),
        }
    )


def direct_inputs(frame: pl.DataFrame, names: Sequence[str]) -> dict[str, Any]:
    kinds = {
        name: "categorical" if frame[name].dtype == pl.String else "continuous" for name in names
    }
    return {
        "arms": frame["variant"].to_numpy(),
        "covariates": {name: frame[name].to_numpy() for name in names},
        "kinds": kinds,
    }


def fit_view(fit: Any, alphas: Sequence[float] = (0.05, 0.01)) -> dict[str, Any]:
    """The public fields of a mixed fit and every projection of each treatment arm."""
    out: dict[str, Any] = {
        name: getattr(fit, name)
        for name in (
            "arm_order",
            "control",
            "n_by_arm",
            "adjusted_means",
            "theta",
            "anchor",
            "layout",
            "covariance",
            "dof",
            "n_min",
            "p",
            "max_leverage",
            "mean_leverage",
            "leverage_trace",
            "is_ratio",
            "covariate_mean_differences",
            "within_arm_scatter",
        )
    }
    for arm in fit.arm_order:
        if arm == fit.control:
            continue
        out[f"balance:{arm}"] = attempt(lambda arm=arm: fit.covariate_balance(arm))
        for alpha in alphas:
            key = f"{arm}:alpha:{alpha}"
            out[f"absolute:{key}"] = attempt(
                lambda arm=arm, alpha=alpha: fit.absolute(arm, alpha=alpha)
            )
            if not fit.is_ratio:
                out[f"relative:{key}"] = attempt(
                    lambda arm=arm, alpha=alpha: fit.relative(arm, alpha=alpha)
                )
                continue
            for scale in ("log", "absolute"):
                out[f"ratio_{scale}:{key}"] = attempt(
                    lambda arm=arm, alpha=alpha, scale=scale: fit.ratio(
                        arm, scale=scale, alpha=alpha
                    )
                )
    return out


def direct_fit(
    frame: pl.DataFrame, names: Sequence[str], *, ratio: bool = False, **more: Any
) -> Any:
    inputs = direct_inputs(frame, names)
    order = sorted(set(inputs["arms"].tolist()))
    outcome = (
        {"numerator": frame["revenue"].to_numpy(), "denominator": frame["orders"].to_numpy()}
        if ratio
        else {}
    )
    return fit_cuped_multicovariate(
        None if ratio else frame["revenue"].to_numpy(),
        inputs["arms"],
        control=C,
        arm_order=order,
        covariates=inputs["covariates"],
        kinds=inputs["kinds"],
        **outcome,
        **more,
    )


@call(
    "estimator.multicovariate_fit",
    "fit_cuped_multicovariate on per-unit arrays: mean and ratio, two and three arms",
)
def estimator_multicovariate_fit():
    base = units()
    three = units(
        360, 5, arms=(C, "variant_a", "variant_b"), effects={"variant_a": 0.4, "variant_b": 0.9}
    )
    names = ("pre_revenue", "country", "device")
    return {
        "mean": attempt(lambda: fit_view(direct_fit(base, names))),
        "ratio": attempt(lambda: fit_view(direct_fit(base, names, ratio=True))),
        "three_arms_mean": attempt(lambda: fit_view(direct_fit(three, names))),
        "three_arms_ratio": attempt(lambda: fit_view(direct_fit(three, names, ratio=True))),
        "no_covariates": attempt(lambda: fit_view(direct_fit(base, ()))),
        "eighty_balanced_units": attempt(
            lambda: fit_view(
                direct_fit(balanced_witness(2), ("country", "device", "new_user", "pre_revenue"))
            )
        ),
        "other_control_and_arm_pairs": attempt(
            lambda: {
                "a_vs_b_absolute": direct_fit(three, names).absolute(
                    "variant_a", control="variant_b"
                ),
                "b_vs_a_relative": direct_fit(three, names).relative(
                    "variant_b", control="variant_a"
                ),
                "control_vs_a_absolute": direct_fit(three, names).absolute(C, control="variant_a"),
                "ratio_b_vs_a_log": direct_fit(three, names, ratio=True).ratio(
                    "variant_b", control="variant_a"
                ),
            }
        ),
    }


@call(
    "estimator.multicovariate_components",
    "return_components: the fit state and inference summary, finalized again",
)
def estimator_multicovariate_components():
    frame = even_design(10, 2).with_columns((2.0 + pl.col("x0").abs()).alias("orders"))
    out = {}
    for label, ratio in (("mean", False), ("ratio", True)):

        def one(*, ratio: bool = ratio):
            state, summary_, fit = direct_fit(
                frame, ("x0", "x1"), ratio=ratio, return_components=True
            )
            again = finalize_fit(state, summary_)
            return {
                "state": state,
                "summary": summary_,
                "fit": fit_view(fit),
                "finalized_again_equal": fit_view(again) == fit_view(fit),
                "summary_merged_with_itself_is_itself": summary_.merge(summary_) is summary_,
            }

        out[label] = attempt(one)
    return out


@call(
    "estimator.multicovariate_missing",
    "missing values on arrays: refuse, impute-indicator, None and NaN, a null category",
)
def estimator_multicovariate_missing():
    base = units(120, 7)
    arms = base["variant"].to_numpy()
    y = base["revenue"].to_numpy()
    pre = base["pre_revenue"].to_numpy().copy()
    pre[::9] = np.nan
    pre_objects = np.array([None if np.isnan(v) else v for v in pre], dtype=object)
    country = np.array(
        [
            None if index % 8 == 2 else value
            for index, value in enumerate(base["country"].to_list())
        ],
        dtype=object,
    )

    def fit(
        covariates: Mapping[str, Any], kinds: Mapping[str, str], missing: Mapping[str, str] | None
    ):
        return fit_view(
            fit_cuped_multicovariate(
                y,
                arms,
                control=C,
                arm_order=(C, T),
                covariates=covariates,
                kinds=kinds,
                missing=missing,
            )
        )

    continuous = {"pre": "continuous"}
    return refusals(
        {
            "nan_refused_by_default": lambda: fit({"pre": pre}, continuous, None),
            "nan_refused": lambda: fit({"pre": pre}, continuous, {"pre": "refuse"}),
            "nan_indicator": lambda: fit({"pre": pre}, continuous, {"pre": "impute-indicator"}),
            "none_indicator": lambda: fit(
                {"pre": pre_objects}, continuous, {"pre": "impute-indicator"}
            ),
            "zero_policy": lambda: fit({"pre": pre}, continuous, {"pre": "zero"}),
            "impute_policy": lambda: fit({"pre": pre}, continuous, {"pre": "impute"}),
            "null_category_refused": lambda: fit(
                {"country": country}, {"country": "categorical"}, None
            ),
            "null_category_level": lambda: fit(
                {"country": country}, {"country": "categorical"}, {"country": "impute-indicator"}
            ),
            "missing_category_marker": lambda: {
                "marker": MISSING_CATEGORY,
                "value": MISSING_CATEGORY.value,
            },
            "two_columns_one_mask": lambda: fit(
                {"pre": pre, "twice": 2.0 * pre + 1.0 + y * 0.0 + np.arange(len(y)) % 3},
                {"pre": "continuous", "twice": "continuous"},
                {"pre": "impute-indicator", "twice": "impute-indicator"},
            ),
            "every_value_missing": lambda: fit(
                {"pre": np.full(len(y), np.nan)}, continuous, {"pre": "impute-indicator"}
            ),
        }
    )


@call(
    "estimator.multicovariate_refusals",
    "array requests the mixed fit refuses before or after fitting",
)
def estimator_multicovariate_refusals():
    base = units(60, 7)
    arms = base["variant"].to_numpy()
    y = base["revenue"].to_numpy()
    den = base["orders"].to_numpy()
    pre = base["pre_revenue"].to_numpy()
    cov = {"covariates": {"pre": pre}, "kinds": {"pre": "continuous"}}

    def fit(y_: Any = y, arms_: Any = arms, control: Any = C, order: Any = (C, T), **more: Any):
        return fit_cuped_multicovariate(
            y_, arms_, control=control, arm_order=order, **{**cov, **more}
        )

    with_inf = y.copy()
    with_inf[5] = np.inf
    good = fit()
    ratio = fit(None, numerator=y, denominator=den)
    return refusals(
        {
            "control_not_in_order": lambda: fit(control="holdout"),
            "one_arm_in_order": lambda: fit(order=(C,)),
            "repeated_arm_in_order": lambda: fit(order=(C, T, T)),
            "arm_in_order_not_observed": lambda: fit(order=(C, T, "variant_b")),
            "observed_arm_not_in_order": lambda: fit(
                arms_=np.where(np.arange(len(arms)) == 0, "other", arms)
            ),
            "arms_two_dimensional": lambda: fit(arms_=arms.reshape(2, -1)),
            "one_unit_arm": lambda: fit(
                y[:31], np.array([C] + [T] * 30), covariates={"pre": pre[:31]}
            ),
            "outcome_wrong_length": lambda: fit(y[:-1]),
            "outcome_infinite": lambda: fit(with_inf),
            "outcome_nan": lambda: fit(np.where(np.arange(len(y)) == 2, np.nan, y)),
            "numerator_infinite": lambda: fit(None, numerator=with_inf, denominator=den),
            "denominator_nan": lambda: fit(
                None, numerator=y, denominator=np.where(np.arange(len(y)) == 2, np.nan, den)
            ),
            "y_and_components": lambda: fit(numerator=y, denominator=den),
            "numerator_only": lambda: fit(None, numerator=y),
            "no_outcome": lambda: fit(None),
            "kinds_without_values": lambda: fit(kinds={"pre": "continuous", "other": "continuous"}),
            "missing_names_unknown_covariate": lambda: fit(missing={"other": "refuse"}),
            "unknown_kind": lambda: fit(kinds={"pre": "ordinal"}),
            "covariate_wrong_length": lambda: fit(covariates={"pre": pre[:-1]}),
            "continuous_text": lambda: fit(covariates={"pre": base["country"].to_numpy()}),
            "continuous_infinite": lambda: fit(
                covariates={"pre": np.where(np.arange(len(y)) == 2, np.inf, pre)}
            ),
            "continuous_objects": lambda: fit(
                covariates={"pre": np.array([Decimal("1.5")] * len(y), dtype=object)}
            ),
            "categorical_numbers": lambda: fit(
                covariates={"pre": base["pre_orders"].to_numpy()}, kinds={"pre": "categorical"}
            ),
            "denominator_mean_negative": lambda: fit(None, numerator=y, denominator=-den),
            "alpha_zero": lambda: good.absolute(T, alpha=0.0),
            "alpha_one": lambda: good.absolute(T, alpha=1.0),
            "alpha_tiny": lambda: good.absolute(T, alpha=1e-300),
            "alpha_nan": lambda: good.relative(T, alpha=float("nan")),
            "unknown_arm": lambda: good.absolute("variant_b"),
            "arm_is_control": lambda: good.absolute(C),
            "unknown_control": lambda: good.relative(T, control="holdout"),
            "balance_unknown_arm": lambda: good.covariate_balance("variant_b"),
            "ratio_of_a_mean_fit": lambda: good.ratio(T),
            "relative_of_a_ratio_fit": lambda: ratio.relative(T),
            "absolute_of_a_ratio_fit": lambda: ratio.absolute(T),
            "ratio_unknown_scale": lambda: ratio.ratio(T, scale="percent"),
            "relative_negative_mean": lambda: fit(y - 40.0).relative(T),
            "absolute_negative_mean": lambda: fit(y - 40.0).absolute(T),
            "ratio_negative_numerator": lambda: fit(
                None, numerator=y - 40.0, denominator=den
            ).ratio(T),
        }
    )


def cells_of(frame: pl.DataFrame, names: Sequence[str], *, ratio: bool = False, **more: Any) -> Any:
    outcome = (
        {"numerator": frame["revenue"].to_numpy(), "denominator": frame["orders"].to_numpy()}
        if ratio
        else {}
    )
    return categorical_cells(
        None if ratio else frame["revenue"].to_numpy(),
        frame["variant"].to_numpy(),
        identity=("cells", "revenue", tuple(names)),
        control=C,
        arm_order=tuple(more.pop("arm_order", (C, T))),
        covariates={name: np.array(frame[name].to_list(), dtype=object) for name in names},
        **outcome,
        **more,
    )


@call(
    "estimator.categorical_cells",
    "joint cells from units, their fit, and the same fit from per-unit arrays",
)
def estimator_categorical_cells():
    base = units()
    names = ("country", "device")
    out = {}
    for label, ratio in (("mean", False), ("ratio", True)):

        def one(*, ratio: bool = ratio):
            cells = cells_of(base, names, ratio=ratio)
            return {
                "cells": cells,
                "fit": fit_view(fit_categorical_cells(cells, control=C)),
                "unit_fit": fit_view(direct_fit(base, names, ratio=ratio)),
            }

        out[label] = attempt(one)
    three = units(360, 5, arms=(C, "variant_a", "variant_b"))
    out["three_arms"] = attempt(
        lambda: fit_view(
            fit_categorical_cells(
                cells_of(three, names, arm_order=(C, "variant_a", "variant_b")), control=C
            )
        )
    )
    out["two_of_three_arms"] = attempt(
        lambda: fit_view(
            fit_categorical_cells(
                select_cell_arms(
                    cells_of(three, names, arm_order=(C, "variant_a", "variant_b")),
                    (C, "variant_b"),
                ),
                control=C,
            )
        )
    )
    out["null_level"] = attempt(
        lambda: {
            "cells": cells_of(
                with_nulls(base, "country", 8, offset=2),
                ("country",),
                missing={"country": "impute-indicator"},
            ),
            "fit": fit_view(
                fit_categorical_cells(
                    cells_of(
                        with_nulls(base, "country", 8, offset=2),
                        ("country",),
                        missing={"country": "impute-indicator"},
                    ),
                    control=C,
                )
            ),
        }
    )
    out["no_covariates"] = attempt(
        lambda: fit_view(fit_categorical_cells(cells_of(base, ()), control=C))
    )
    return out


@call(
    "estimator.categorical_merge",
    "cells of two and three partitions merged, against the unpartitioned cells",
)
def estimator_categorical_merge():
    base = units()
    names = ("country", "device")
    index = pl.int_range(pl.len())
    out = {}
    for label, ratio in (("mean", False), ("ratio", True)):

        def one(*, ratio: bool = ratio):
            whole = cells_of(base, names, ratio=ratio)
            halves = [cells_of(base.filter(index % 2 == k), names, ratio=ratio) for k in range(2)]
            thirds = [cells_of(base.filter(index % 3 == k), names, ratio=ratio) for k in range(3)]
            two = halves[0].merge(halves[1])
            three = thirds[0].merge(thirds[1]).merge(thirds[2])
            return {
                "merged_two": two,
                "fit_whole": fit_view(fit_categorical_cells(whole, control=C)),
                "fit_merged_two": fit_view(fit_categorical_cells(two, control=C)),
                "fit_merged_three": fit_view(fit_categorical_cells(three, control=C)),
                "fit_merged_other_order": fit_view(
                    fit_categorical_cells(halves[1].merge(halves[0]), control=C)
                ),
            }

        out[label] = attempt(one)
    by_country = [cells_of(base.filter(pl.col("country") == level), names) for level in COUNTRIES]
    out["partitions_with_disjoint_levels"] = attempt(
        lambda: fit_view(
            fit_categorical_cells(
                by_country[0].merge(by_country[1]).merge(by_country[2]), control=C
            )
        )
    )
    out["partition_with_one_arm"] = attempt(
        lambda: fit_view(
            fit_categorical_cells(
                cells_of(base.filter(pl.col("variant") == C), names).merge(
                    cells_of(base.filter(pl.col("variant") == T), names)
                ),
                control=C,
            )
        )
    )
    return out


@call("estimator.categorical_refusals", "cells that cannot be built, merged or fitted")
def estimator_categorical_refusals():
    base = units(120, 7)
    names = ("country",)
    good = cells_of(base, names)
    other_identity = categorical_cells(
        base["revenue"].to_numpy(),
        base["variant"].to_numpy(),
        identity=("cells", "another"),
        control=C,
        arm_order=(C, T),
        covariates={"country": np.array(base["country"].to_list(), dtype=object)},
    )
    offset = base.with_columns((pl.col("revenue") + 1e17).alias("revenue"))
    big = cells_of(base.with_columns((pl.col("revenue") * 1e150).alias("revenue")), names)
    replace = lambda **changes: type(good)(  # noqa: E731
        **{
            **{name: getattr(good, name) for name in good.__dataclass_fields__},
            **changes,
        }
    )
    return refusals(
        {
            "merge_other_identity": lambda: good.merge(other_identity),
            "merge_other_arm_order": lambda: good.merge(cells_of(base, names, arm_order=(T, C))),
            "merge_other_covariates": lambda: good.merge(cells_of(base, ("device",))),
            "merge_other_missing_policy": lambda: good.merge(
                cells_of(base, names, missing={"country": "impute-indicator"})
            ),
            "merge_mean_with_ratio": lambda: good.merge(cells_of(base, names, ratio=True)),
            "merge_cancelling_offsets": lambda: fit_view(
                fit_categorical_cells(
                    cells_of(offset.filter(pl.int_range(pl.len()) % 2 == 0), names).merge(
                        cells_of(
                            offset.filter(pl.int_range(pl.len()) % 2 == 1).with_columns(
                                (-pl.col("revenue")).alias("revenue")
                            ),
                            names,
                        )
                    ),
                    control=C,
                )
            ),
            "merge_large_values": lambda: fit_view(
                fit_categorical_cells(big.merge(big), control=C)
            ),
            "numbers_as_categories": lambda: categorical_cells(
                base["revenue"].to_numpy(),
                base["variant"].to_numpy(),
                identity=("cells",),
                control=C,
                arm_order=(C, T),
                covariates={"k": base["pre_orders"].to_numpy().astype(object)},
            ),
            "null_refused": lambda: cells_of(with_nulls(base, "country", 8), names),
            "unknown_policy": lambda: cells_of(base, names, missing={"country": "zero"}),
            "empty_identity": lambda: replace(identity=()),
            "negative_count": lambda: replace(
                counts=tuple(tuple(-1 for _ in row) for row in good.counts)
            ),
            "float_count": lambda: replace(
                counts=tuple(tuple(float(v) for v in row) for row in good.counts)
            ),
            "duplicate_patterns": lambda: replace(
                patterns=(good.patterns[0],) * len(good.patterns)
            ),
            "duplicate_arms": lambda: replace(arms=(C, C)),
            "unknown_level_in_pattern": lambda: replace(levels=(("CA", "GB"),)),
            "non_text_level": lambda: replace(levels=((1, 2, 3),)),
            "bad_null_metadata": lambda: replace(null_metadata=(("zero", False),)),
            "exponent_out_of_range": lambda: replace(outcome_exponents=((2000, 2000),)),
            "non_finite_reference": lambda: replace(outcome_references=((float("nan"), 1.0),)),
            "names_do_not_match_columns": lambda: replace(covariate_names=("country", "device")),
            "fit_without_names": lambda: fit_categorical_cells(
                replace(covariate_names=()), control=C
            ),
            "fit_unknown_control": lambda: fit_categorical_cells(good, control="holdout"),
            "select_unknown_arm": lambda: select_cell_arms(good, (C, "variant_b")),
            "select_no_arms": lambda: select_cell_arms(good, ()),
            "fit_one_arm": lambda: fit_categorical_cells(select_cell_arms(good, (C,)), control=C),
            "fit_thin_level": lambda: fit_categorical_cells(
                cells_of(
                    base.with_columns(
                        pl.when(pl.int_range(pl.len()) == 0)
                        .then(pl.lit("MX"))
                        .otherwise(pl.col("country"))
                        .alias("country")
                    ),
                    names,
                ),
                control=C,
            ),
        }
    )


@call(
    "estimator.balance_tests",
    "covariate_balance and multicovariate_balance: thresholds, abstentions, a statistic past the float range",
)
def estimator_balance_tests():
    def welch(difference: float, **more: Any) -> Any:
        base = {
            "n_control": 50,
            "mean_control": 0.0,
            "var_control": 1.0,
            "n_treatment": 50,
            "mean_treatment": difference,
            "var_treatment": 1.0,
        }
        return covariate_balance(**{**base, **more})

    eye = ((49.0, 0.0), (0.0, 49.0))

    def hotelling(difference: Sequence[float], **more: Any) -> Any:
        base = {
            "mean_control": (0.0,) * len(difference),
            "mean_treatment": tuple(difference),
            "n_control": 50,
            "n_treatment": 50,
            "scatter_control": eye,
            "scatter_treatment": eye,
        }
        return multicovariate_balance(**{**base, **more})

    return refusals(
        {
            "welch_balanced": lambda: welch(0.0),
            "welch_just_inside": lambda: welch(0.678),
            "welch_just_outside": lambda: welch(0.679),
            "welch_negative_difference": lambda: welch(-0.9),
            "welch_other_alpha": lambda: welch(0.5, alpha=0.05),
            "welch_unequal_arms": lambda: welch(
                0.4, n_control=10, var_control=4.0, n_treatment=900
            ),
            "welch_one_arm_constant": lambda: welch(0.9, var_control=0.0),
            "welch_both_arms_constant": lambda: welch(0.9, var_control=0.0, var_treatment=0.0),
            "welch_one_unit_arm": lambda: welch(0.9, n_control=1),
            "welch_two_unit_arms": lambda: welch(0.9, n_control=2, n_treatment=2),
            "welch_statistic_past_float_range": lambda: welch(
                1e300, var_control=1e-320, var_treatment=0.0
            ),
            "welch_infinite_difference": lambda: welch(float("inf")),
            "hotelling_balanced": lambda: hotelling((0.0, 0.0)),
            "hotelling_just_inside": lambda: hotelling((0.545, 0.545)),
            "hotelling_just_outside": lambda: hotelling((0.55, 0.55)),
            "hotelling_other_alpha": lambda: hotelling((0.3, 0.3), alpha=0.05),
            "hotelling_correlated": lambda: hotelling(
                (0.5, -0.5),
                scatter_control=((49.0, 40.0), (40.0, 49.0)),
                scatter_treatment=((49.0, 40.0), (40.0, 49.0)),
            ),
            "hotelling_no_scatter": lambda: hotelling(
                (0.5, 0.5), scatter_control=(), scatter_treatment=()
            ),
            "hotelling_one_unit_arm": lambda: hotelling((0.5, 0.5), n_control=1),
            "hotelling_no_columns": lambda: hotelling(()),
            "hotelling_more_columns_than_units": lambda: hotelling(
                (0.5, 0.5), n_control=2, n_treatment=2, scatter_control=eye, scatter_treatment=eye
            ),
            "hotelling_singular": lambda: hotelling(
                (0.5, 0.5),
                scatter_control=((49.0, 49.0), (49.0, 49.0)),
                scatter_treatment=((49.0, 49.0), (49.0, 49.0)),
            ),
            "hotelling_constant_column": lambda: hotelling(
                (0.5, 0.5),
                scatter_control=((49.0, 0.0), (0.0, 0.0)),
                scatter_treatment=((49.0, 0.0), (0.0, 0.0)),
            ),
            "hotelling_non_finite": lambda: hotelling((float("inf"), 0.5)),
            "sequential_boundary": lambda: {
                f"count:{count}:rho:{rho}": covariate_balance_boundary(count, rho)
                for count in (4, 100, 10_000)
                for rho in (Fraction(1, 10), Fraction(1, 2))
            },
            "sequential_crossing": lambda: {
                label: covariate_balance_crosses_boundary(
                    **{
                        "difference": Fraction(1, 2),
                        "scatter_control": Fraction(49),
                        "n_control": 50,
                        "scatter_treatment": Fraction(49),
                        "n_treatment": 50,
                        "count": 100,
                        "rho": Fraction(1, 10),
                        "start_count": 2,
                        **changes,
                    }
                )
                for label, changes in (
                    ("inside", {}),
                    ("outside", {"difference": Fraction(2)}),
                    ("below_start_count", {"start_count": 60}),
                    ("one_unit_arm", {"n_control": 1}),
                    (
                        "no_scatter",
                        {"scatter_control": Fraction(0), "scatter_treatment": Fraction(0)},
                    ),
                )
            },
        }
    )


# --------------------------------------------------------------------------------------
# evidence.*: the saved CUPED evidence of a moments cube. ``export_moments`` writes it,
# ``from_moments`` reads it back; a call is the whole sequence.
# --------------------------------------------------------------------------------------

SCALAR_AND_MIXED = [
    mean_metric(
        decision_method=CUPED,
        sensitivity_methods=(
            multi(PRE, COUNTRY, name="mixed"),
            multi(COUNTRY, DEVICE, name="cells"),
            UNADJUSTED,
        ),
    ),
    ratio_metric(
        decision_method=CUPED,
        sensitivity_methods=(
            multi(PRE, COUNTRY, name="mixed"),
            multi(COUNTRY, DEVICE, name="cells"),
        ),
    ),
    conversion_metric(decision_method=multi(PRE, name="mixed"), sensitivity_methods=(CUPED,)),
]
REPLAY_METRICS = [mean_metric(), ratio_metric(), conversion_metric()]


def export_rows(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    """The rows of the cube ``export_moments`` writes for this pair."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "moments.parquet"
        export_moments(experiment, reader, path)
        return pl.read_parquet(path).to_dicts()


def exported(frame: Any, metrics: Any, **binding: Any) -> list[dict[str, Any]]:
    base = {"shape": "summary", "unit": "user_id", "group": "variant", "control": C}
    base.update(binding)
    if "design" in base:
        base.pop("control")
    return export_rows(*from_frame(frame, metrics=metrics, **base))


def replay(
    rows: Sequence[Mapping[str, Any]],
    metrics: Any = None,
    *,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> Any:
    """Bind saved rows with ``from_moments`` and read them."""
    options = {"control": C, **binding}
    if "design" in options:
        options.pop("control")
    try:
        experiment, reader = from_moments(
            list(rows), metrics=REPLAY_METRICS if metrics is None else metrics, **options
        )
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


def envelopes(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    """The decoded evidence envelopes of a cube, in row order."""
    return [json.loads(row["cuped_evidence"]) for row in rows if row.get("cuped_evidence")]


def edit_envelopes(
    rows: Sequence[Mapping[str, Any]],
    edit: Callable[[dict[str, Any]], Any],
    *,
    kind: str | None = None,
    first_only: bool = True,
) -> list[dict[str, Any]]:
    """The rows with ``edit`` applied to the decoded envelope(s) of ``kind``, written back canonically."""
    out, done = [], False
    for row in rows:
        row = dict(row)
        if row.get("cuped_evidence") and not (done and first_only):
            body = json.loads(row["cuped_evidence"])
            if kind is None or body["kind"] == kind:
                changed = edit(body)
                body = changed if isinstance(changed, (str, dict)) else body
                row["cuped_evidence"] = body if isinstance(body, str) else canonical(body)
                done = True
        out.append(row)
    return out


def canonical(body: Any) -> str:
    """The canonical JSON text of an envelope, as the package's public digest helper writes it."""
    return canonical_json_bytes(body).decode()


@call(
    "evidence.export_format_13",
    "export of scalar, mixed and categorical requests: the cube's rows and envelopes",
)
def evidence_export_format_13():
    rows = exported(units(), SCALAR_AND_MIXED)
    return {
        "rows": rows,
        "formats": sorted({row["moments_format"] for row in rows}),
        "envelope_kinds": [
            (body["metric"], body["kind"], body["method"]["variance_reduction"])
            for body in envelopes(rows)
        ],
    }


@call(
    "evidence.replay_format_13", "the frame's readout and the replayed cube's readout, side by side"
)
def evidence_replay_format_13():
    frame = units()
    return {
        "frame": summary(frame, SCALAR_AND_MIXED),
        "replay": replay(exported(frame, SCALAR_AND_MIXED)),
    }


@call(
    "evidence.export_format_12",
    "one scalar family per metric and no mixed request stays in format 12",
)
def evidence_export_format_12():
    frame = units()
    metrics = three_kinds(decision_method=CUPED, sensitivity_methods=(UNADJUSTED,))
    rows = exported(frame, metrics)
    return {
        "rows": rows,
        "frame": summary(frame, metrics),
        "replay": replay(rows),
        "outcome_only": {
            "rows": exported(frame, three_kinds()),
            "replay": replay(exported(frame, three_kinds())),
        },
    }


@call(
    "evidence.format_by_request",
    "which requests move a cube from format 12 to 13, and the envelope kinds they add",
)
def evidence_format_by_request():
    frame = units()
    other = Method.cuped(covariates=PRE_ORDERS, name="orders_history")
    relabelled = Method.cuped(covariates=PRE, name="same_recipe")
    requests = {
        "unadjusted": mean_metric(),
        "scalar": mean_metric(decision_method=CUPED),
        "scalar_twice_one_recipe": mean_metric(
            decision_method=CUPED, sensitivity_methods=(relabelled,)
        ),
        "two_scalar_families": mean_metric(decision_method=CUPED, sensitivity_methods=(other,)),
        "scalar_policies_differ": mean_metric(
            decision_method=CUPED,
            sensitivity_methods=(
                Method.cuped(
                    covariates=CupedCovariate(
                        name="pre_revenue", kind="continuous", missing="zero"
                    ),
                    name="zero_filled",
                ),
            ),
        ),
        "mixed_continuous": mean_metric(decision_method=multi(PRE)),
        "mixed_categorical": mean_metric(decision_method=multi(COUNTRY)),
        "mixed_both": mean_metric(decision_method=multi(PRE, COUNTRY)),
        "mixed_twice_one_recipe": mean_metric(
            decision_method=multi(PRE), sensitivity_methods=(multi(PRE, name="again"),)
        ),
        "ratio_scalar": ratio_metric(decision_method=CUPED),
        "ratio_categorical": ratio_metric(decision_method=multi(COUNTRY, DEVICE)),
        "conversion_categorical": conversion_metric(decision_method=multi(COUNTRY)),
    }
    out = {}
    for label, metric in requests.items():

        def one(metric: Any = metric):
            rows = exported(frame, [metric])
            return {
                "format": sorted({row["moments_format"] for row in rows}),
                "record_kinds": [row.get("record_kind") for row in rows],
                "envelopes": [
                    (body["kind"], body["method"], body["population"], body["version"])
                    for body in envelopes(rows)
                ],
                "replay": replay(
                    rows,
                    [
                        MetricSpec(
                            name=metric.name,
                            type=metric.type,
                            numerator=metric.numerator,
                            denominator=metric.denominator,
                        )
                    ],
                ),
            }

        out[label] = attempt(one)
    return out


@call(
    "evidence.replay_options",
    "replay at another alpha and alternative, with fewer metrics, another control spelling",
)
def evidence_replay_options():
    rows = exported(
        units(),
        SCALAR_AND_MIXED,
        design=HALF,
        plan=AnalysisPlan(primary="revenue", secondaries=("revenue_per_order", "converted")),
    )
    return {
        "as_exported": replay(rows, design=HALF),
        "alpha_and_alternative": replay(
            rows,
            design=HALF,
            plan=AnalysisPlan(
                primary="revenue",
                secondaries=("revenue_per_order", "converted"),
                alpha=0.01,
                alternative="greater",
            ),
        ),
        "one_metric": replay(rows, [mean_metric()], design=HALF),
        "metric_not_in_cube": replay(rows, [mean_metric("basket")], design=HALF),
        "wrong_metric_type": replay(
            rows, [conversion_metric(), MetricSpec(name="revenue", type="conversion")], design=HALF
        ),
        "control_only": replay(rows),
        "other_control": replay(rows, control=T),
        "unknown_control": replay(rows, control="holdout"),
        "other_experiment_id": replay(rows, design=HALF, experiment_id="renamed"),
        "breakout_view": attempt(
            lambda: (
                lambda pair: (
                    run(
                        pair[0].with_views(increment.View.breakout(())),
                        pair[1],
                        views=(increment.View.breakout(()),),
                    )
                    .readout(increment.View.breakout(()))
                    .to_frame(backend="polars")
                )
            )(from_moments(rows, metrics=REPLAY_METRICS, design=HALF))
        ),
    }


@call(
    "evidence.replay_methods",
    "replay with methods the cube has no evidence for, another label, another policy",
)
def evidence_replay_methods():
    frame = with_nulls(units(), "pre_revenue", 9)
    imputed = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    scalar = Method.cuped(covariates=imputed)
    rows12 = exported(frame, [mean_metric(decision_method=scalar)])
    rows13 = exported(
        frame,
        [
            mean_metric(
                decision_method=scalar,
                sensitivity_methods=(
                    multi(COUNTRY, name="cells"),
                    multi(imputed.model_copy(update={"missing": "impute-indicator"}), name="mixed"),
                ),
            )
        ],
    )
    one = [mean_metric()]

    def with_methods(rows: Any, **methods: Any) -> Any:
        return replay(rows, one, reading={"run_options": methods})

    out = {}
    for label, rows in (("format_12", rows12), ("format_13", rows13)):
        out[label] = {
            "as_exported": replay(rows, one),
            "same_recipe_other_label": with_methods(
                rows, decision_method=Method.cuped(covariates=imputed, name="relabelled")
            ),
            "other_policy": with_methods(
                rows,
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
                ),
            ),
            "policy_refuse": with_methods(rows, decision_method=Method.cuped(covariates=PRE)),
            "other_covariate": with_methods(
                rows, decision_method=Method.cuped(covariates=PRE_ORDERS)
            ),
            "implicit_covariate": with_methods(rows, decision_method=Method.cuped()),
            "unadjusted_only": with_methods(
                rows, decision_method=UNADJUSTED, sensitivity_methods=()
            ),
            "mixed_without_evidence": with_methods(
                rows, decision_method=multi(DEVICE, name="devices")
            ),
            "mixed_other_label": with_methods(
                rows, decision_method=multi(COUNTRY, name="by_country")
            ),
            "declared_on_metric": replay(
                rows, [mean_metric(decision_method=Method.cuped(covariates=PRE_ORDERS))]
            ),
        }
    return out


@call("evidence.round_trip", "export, replay, export the replay again, replay that: every step")
def evidence_round_trip():
    frame = units()
    first = exported(frame, SCALAR_AND_MIXED)
    step_one = from_moments(first, metrics=REPLAY_METRICS, control=C)
    return {
        "step_1_export_twice_equal": exported(frame, SCALAR_AND_MIXED) == first,
        "step_2_replay": read(*step_one),
        "step_3_replay_again_same_reader": read(*step_one),
        "step_4_export_the_replay": attempt(lambda: export_rows(*step_one)),
        "rows_survive_pickle_and_deepcopy": attempt(
            lambda: {
                "pickle": replay(pickle.loads(pickle.dumps(first)))["readout"],
                "deepcopy": replay(copy.deepcopy(first))["readout"],
            }
        ),
    }


@call(
    "evidence.row_order_and_subsets",
    "rows reversed, evidence rows first, one arm's rows dropped, rows of two cubes together",
)
def evidence_row_order_and_subsets():
    frame = units()
    rows = exported(frame, SCALAR_AND_MIXED)
    other = exported(units(240, 11), SCALAR_AND_MIXED)
    ordinary = [row for row in rows if not row.get("cuped_evidence")]
    evidence = [row for row in rows if row.get("cuped_evidence")]
    return {
        "reversed": replay(rows[::-1]),
        "evidence_first": replay(evidence + ordinary),
        "without_evidence_rows": replay(ordinary),
        "evidence_rows_only": replay(evidence),
        "without_treatment_rows": replay([row for row in rows if row.get("group_id") != T]),
        "one_metric_rows": replay(
            [row for row in rows if row.get("metric") in ("revenue", None)], [mean_metric()]
        ),
        "cube_twice": replay(rows + rows),
        "two_cubes": replay(rows + other),
        "evidence_of_another_cube": replay(
            ordinary + [row for row in other if row.get("cuped_evidence")]
        ),
        "no_rows": replay([]),
    }


@call(
    "evidence.envelope_refusals",
    "edited envelopes: version, kind, duplicates, source, canonical form, contents",
)
def evidence_envelope_refusals():
    rows = exported(units(), SCALAR_AND_MIXED)
    first_evidence = next(row for row in rows if row.get("cuped_evidence"))

    def edited(edit: Callable[[dict[str, Any]], Any], **more: Any) -> Any:
        return replay(edit_envelopes(rows, edit, **more))

    def set_(path: Sequence[Any], value: Any) -> Callable[[dict[str, Any]], None]:
        def edit(body: dict[str, Any]) -> None:
            target = body
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value

        return edit

    def drop(key: str) -> Callable[[dict[str, Any]], None]:
        return lambda body: body.pop(key) and None

    def raw(text: Callable[[str], str]) -> Callable[[dict[str, Any]], str]:
        return lambda body: text(canonical(body))

    return {
        "version_2": edited(set_(["version"], 2)),
        "version_0": edited(set_(["version"], 0)),
        "version_text": edited(set_(["version"], "1")),
        "version_float": edited(set_(["version"], 1.0)),
        "kind_unknown": edited(set_(["kind"], "ridge_moments")),
        "kind_swapped": edited(set_(["kind"], "categorical_cells"), kind="scalar_moments"),
        "population_unknown": edited(set_(["population"], "exposed")),
        "population_triggered": edited(set_(["population"], "triggered")),
        "breakout_not_null": edited(set_(["breakout"], {"country": "US"})),
        "metric_renamed": edited(set_(["metric"], "basket")),
        "metric_other": edited(set_(["metric"], "converted"), kind="scalar_moments"),
        "source_digest_changed": edited(set_(["source_sha256"], "0" * 64)),
        "source_digest_malformed": edited(set_(["source_sha256"], "abc")),
        "method_label_added": edited(lambda body: body["method"].update(name="cuped") or None),
        "method_reduction_changed": edited(
            set_(["method", "variance_reduction"], "cuped_multicovariate"), kind="scalar_moments"
        ),
        "method_covariate_renamed": edited(
            lambda body: body["method"]["covariates"][0].update(name="other") or None,
            kind="scalar_moments",
        ),
        "missing_field": edited(drop("source_sha256")),
        "missing_evidence": edited(drop("evidence")),
        "extra_field": edited(set_(["note"], "edited")),
        "evidence_empty": edited(set_(["evidence"], {})),
        "not_json": edited(raw(lambda text: text[:-1])),
        "json_array": edited(lambda body: "[1,2]"),
        "whitespace": edited(raw(lambda text: text.replace(",", ", ", 1))),
        "keys_reordered": edited(
            lambda body: json.dumps(dict(reversed(list(body.items()))), separators=(",", ":"))
        ),
        "duplicate_key": edited(raw(lambda text: text[:-1] + ',"version":1}')),
        "nan_literal": edited(raw(lambda text: text.replace('"version":1', '"version":NaN'))),
        "duplicate_envelope": replay([*rows, dict(first_evidence)]),
        "envelope_on_ordinary_row": replay(
            [
                dict(row, cuped_evidence=first_evidence["cuped_evidence"])
                if row.get("metric") == "revenue" and row.get("group_id") == C
                else row
                for row in rows
            ]
        ),
        "record_kind_removed": replay(
            [dict(row, record_kind=None) if row.get("cuped_evidence") else row for row in rows]
        ),
        "record_kind_unknown": replay(
            [
                dict(row, record_kind="cuped_notes") if row.get("cuped_evidence") else row
                for row in rows
            ]
        ),
        "format_12_with_envelopes": replay([dict(row, moments_format=12) for row in rows]),
        "format_14": replay([dict(row, moments_format=14) for row in rows]),
        "mixed_formats": replay(
            [
                dict(row, moments_format=12) if row.get("metric") == "revenue" else row
                for row in rows
            ]
        ),
        "source_identity_changed": replay(
            [dict(row, source_identity='{"artifacts":[],"study_id":"other"}') for row in rows]
        ),
        "source_identity_removed": replay([dict(row, source_identity=None) for row in rows]),
        "decision_plan_removed": replay([dict(row, decision_plan=None) for row in rows]),
    }


@call(
    "evidence.scalar_envelope_contents",
    "edited scalar evidence rows: counts, arms, moments, recipe fields",
)
def evidence_scalar_envelope_contents():
    rows = exported(
        units(),
        [
            mean_metric(
                decision_method=CUPED,
                sensitivity_methods=(Method.cuped(covariates=PRE_ORDERS, name="orders_history"),),
            ),
            ratio_metric(
                decision_method=CUPED,
                sensitivity_methods=(Method.cuped(covariates=PRE_ORDERS, name="orders_history"),),
            ),
        ],
    )
    metrics = [mean_metric(), ratio_metric()]

    def edited(edit: Callable[[list[dict[str, Any]]], Any], *, metric: str = "revenue") -> Any:
        def apply(body: dict[str, Any]) -> None:
            edit(body["evidence"]["rows"])

        seen = False
        out = []
        for row in rows:
            row = dict(row)
            if row.get("cuped_evidence") and not seen:
                body = json.loads(row["cuped_evidence"])
                if body["metric"] == metric:
                    apply(body)
                    row["cuped_evidence"] = canonical(body)
                    seen = True
            out.append(row)
        return replay(out, metrics)

    def field(name: str, value: Any, index: int = 0) -> Callable[[list[dict[str, Any]]], None]:
        return lambda items: items[index].update({name: value})

    return {
        "unedited": replay(rows, metrics),
        "count_changed": edited(field("n", 7)),
        "count_float": edited(field("n", 120.5)),
        "count_text": edited(field("n", "120")),
        "arm_renamed": edited(field("group_id", "holdout")),
        "arm_dropped": edited(lambda items: items.pop()),
        "arm_repeated": edited(lambda items: items.append(dict(items[0]))),
        "rows_empty": edited(lambda items: items.clear()),
        "metric_differs": edited(field("metric", "basket")),
        "covariate_name_differs": edited(field("covariate_name", "pre_orders")),
        "covariate_names_differ_by_arm": edited(field("covariate_name", "other", 1)),
        "policy_differs": edited(field("missing", "zero")),
        "policy_unknown": edited(field("missing", "drop")),
        "x_role_removed": edited(field("x_role", None)),
        "x_role_uptake": edited(field("x_role", "uptake")),
        "covariate_scatter_null": edited(field("cx2", None)),
        "covariate_scatter_negative": edited(field("cx2", -1.0)),
        "covariate_scatter_text": edited(field("cx2", "85.5")),
        "covariate_scatter_integer": edited(field("cx2", 85)),
        "cross_moment_impossible": edited(field("cxy", 1e9)),
        "cross_moment_infinite_text": edited(field("cxy", "inf")),
        "covariate_scatter_zero_one_arm": edited(
            lambda items: items[0].update(cx2=0.0, cxy=0.0, cx1=0.0)
        ),
        "covariate_scatter_zero_both_arms": edited(
            lambda items: [item.update(cx2=0.0, cxy=0.0, cx1=0.0) for item in items] and None
        ),
        "unknown_field": edited(field("note", "edited")),
        "field_removed": edited(lambda items: items[0].pop("ref_x") and None),
        "ratio_denominator_cross_null": edited(field("cxden", None), metric="revenue_per_order"),
        "ratio_denominator_cross_impossible": edited(
            field("cxden", 1e9), metric="revenue_per_order"
        ),
        "ratio_denominator_third_moment_null": edited(
            field("cden3", None), metric="revenue_per_order"
        ),
    }


@call(
    "evidence.categorical_envelope_contents",
    "edited categorical cells: counts, patterns, levels, moments, exponents",
)
def evidence_categorical_envelope_contents():
    method = multi(COUNTRY, DEVICE, name="cells")
    rows = exported(
        units(), [mean_metric(decision_method=method), ratio_metric(decision_method=method)]
    )
    metrics = [mean_metric(), ratio_metric()]

    def edited(edit: Callable[[dict[str, Any]], Any]) -> Any:
        return replay(
            edit_envelopes(rows, lambda body: edit(body["evidence"]), kind="categorical_cells"),
            metrics,
        )

    def put(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
        return lambda evidence: evidence.update({name: value})

    def bump(evidence: dict[str, Any]) -> None:
        evidence["counts"][0][0] += 1

    def swap_patterns(evidence: dict[str, Any]) -> None:
        evidence["patterns"][0], evidence["patterns"][1] = (
            evidence["patterns"][1],
            evidence["patterns"][0],
        )

    def thin(evidence: dict[str, Any]) -> None:
        moved = evidence["counts"][0][0] - 1
        evidence["counts"][0][0] = 1
        evidence["counts"][0][1] += moved

    return {
        "unedited": replay(rows, metrics),
        "count_bumped": edited(bump),
        "count_negative": edited(lambda evidence: evidence["counts"][0].__setitem__(0, -1)),
        "count_float": edited(lambda evidence: evidence["counts"][0].__setitem__(0, 5.5)),
        "one_unit_in_a_cell": edited(thin),
        "patterns_swapped": edited(swap_patterns),
        "pattern_repeated": edited(
            lambda evidence: evidence["patterns"].__setitem__(1, evidence["patterns"][0])
        ),
        "pattern_unknown_level": edited(
            lambda evidence: evidence["patterns"][0].__setitem__(0, "MX")
        ),
        "level_removed": edited(lambda evidence: evidence["levels"][0].pop() and None),
        "level_number": edited(lambda evidence: evidence["levels"][0].__setitem__(0, 3)),
        "arms_reversed": edited(lambda evidence: evidence["arms"].reverse()),
        "arm_renamed": edited(lambda evidence: evidence["arms"].__setitem__(1, "holdout")),
        "arm_repeated": edited(lambda evidence: evidence["arms"].__setitem__(1, C)),
        "covariate_renamed": edited(
            lambda evidence: evidence["covariate_names"].__setitem__(0, "region")
        ),
        "covariate_dropped": edited(lambda evidence: evidence["covariate_names"].pop() and None),
        "null_metadata_policy": edited(
            lambda evidence: evidence["null_metadata"][0].__setitem__(0, "impute-indicator")
        ),
        "null_metadata_shape": edited(put("null_metadata", [["refuse"]])),
        "exponent_out_of_range": edited(
            lambda evidence: evidence["outcome_exponents"][0].__setitem__(0, 2000)
        ),
        "exponent_float": edited(
            lambda evidence: evidence["outcome_exponents"][0].__setitem__(0, 5.5)
        ),
        "exponent_changed": edited(
            lambda evidence: evidence["outcome_exponents"][0].__setitem__(
                0, evidence["outcome_exponents"][0][0] + 3
            )
        ),
        "reference_text": edited(
            lambda evidence: evidence["outcome_references"][0].__setitem__(0, "nan")
        ),
        "reference_shifted": edited(
            lambda evidence: evidence["outcome_references"][0].__setitem__(
                0, evidence["outcome_references"][0][0] + 1.0
            )
        ),
        "scatter_negative": edited(
            lambda evidence: evidence["symmetric_cross_moments"][0][0][0].__setitem__(0, -1.0)
        ),
        "scatter_zero": edited(
            lambda evidence: (
                [
                    cell.__setitem__(slice(None), [0.0] * len(cell))
                    for arm in evidence["symmetric_cross_moments"]
                    for row in arm
                    for cell in row
                ]
                and None
            )
        ),
        "first_moment_shifted": edited(
            lambda evidence: evidence["centered_first_moments"][0][0].__setitem__(0, 0.5)
        ),
        "moments_missing_component": edited(
            lambda evidence: evidence["centered_first_moments"][0].append(
                [0.0] * len(evidence["patterns"])
            )
        ),
        "field_removed": edited(lambda evidence: evidence.pop("levels") and None),
        "unknown_field": edited(put("note", "edited")),
        "identity_supplied": edited(put("identity", ["x"])),
    }


@call(
    "evidence.fitted_envelope_contents",
    "edited fitted evidence: fit state and inference summary fields",
)
def evidence_fitted_envelope_contents():
    method = multi(PRE, COUNTRY, name="mixed")
    rows = exported(
        units(), [mean_metric(decision_method=method), ratio_metric(decision_method=method)]
    )
    metrics = [mean_metric(), ratio_metric()]

    def edited(edit: Callable[[dict[str, Any]], Any]) -> Any:
        return replay(
            edit_envelopes(rows, lambda body: edit(body["evidence"]), kind="fitted_multicovariate"),
            metrics,
        )

    def state(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
        return lambda evidence: evidence["fit_state"].update({name: value})

    def summary_(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
        return lambda evidence: evidence["inference_summary"].update({name: value})

    def scale_scores(evidence: dict[str, Any]) -> None:
        for entry in evidence["inference_summary"]["scaled_projected_score_squares"]:
            entry[6] = entry[6] * 4.0

    return {
        "unedited": replay(rows, metrics),
        "evidence_keys": attempt(
            lambda: {
                kind: sorted(body["evidence"][kind])
                for body in envelopes(rows)[:1]
                for kind in sorted(body["evidence"])
            }
        ),
        "adjusted_mean_shifted": edited(
            lambda evidence: evidence["fit_state"]["adjusted_means"].__setitem__(0, 99.0)
        ),
        "counts_changed": edited(
            lambda evidence: evidence["fit_state"]["counts"].__setitem__(0, 7)
        ),
        "control_renamed": edited(state("control", "holdout")),
        "eligible_arms_emptied": edited(state("eligible_arms", [])),
        "width_changed": edited(state("p", 400)),
        "smallest_arm_changed": edited(state("n_min", 3)),
        "is_ratio_flipped": edited(
            lambda evidence: evidence["fit_state"].update(
                is_ratio=not evidence["fit_state"]["is_ratio"]
            )
        ),
        "identity_changed": edited(
            lambda evidence: evidence["fit_state"]["identity"].__setitem__(1, "basket")
        ),
        "state_field_removed": edited(lambda evidence: evidence["fit_state"].pop("theta") and None),
        "state_unknown_field": edited(state("note", "edited")),
        "max_leverage_above_bound": edited(summary_("max_leverage", 0.6)),
        "max_leverage_text": edited(summary_("max_leverage", "nan")),
        "refusal_witness_added": edited(
            summary_("refusal_witness", [["leverage_ratio", 0.5, 0.2]])
        ),
        "score_squares_scaled": edited(scale_scores),
        "score_square_negative": edited(
            lambda evidence: evidence["inference_summary"]["scaled_projected_score_squares"][
                0
            ].__setitem__(6, -1.0)
        ),
        "projection_dropped": edited(
            lambda evidence: (
                evidence["inference_summary"]["scaled_projected_score_squares"].pop() and None
            )
        ),
        "projection_identity_changed": edited(
            lambda evidence: evidence["inference_summary"]["projection_identity"].__setitem__(
                -1, "some-pairs-v1"
            )
        ),
        "fit_identity_changed": edited(
            lambda evidence: evidence["inference_summary"]["fit_identity"].__setitem__(1, "basket")
        ),
        "trace_reduction_dropped": edited(
            lambda evidence: evidence["inference_summary"]["s2"].pop() and None
        ),
        "u_not_square": edited(lambda evidence: evidence["inference_summary"]["u"].pop() and None),
        "covariance_shape": edited(
            lambda evidence: (
                evidence["inference_summary"]["adjusted_component_covariance"].pop() and None
            )
        ),
        "summary_field_removed": edited(
            lambda evidence: evidence["inference_summary"].pop("s4") and None
        ),
        "summary_missing": edited(lambda evidence: evidence.pop("inference_summary") and None),
        "state_missing": edited(lambda evidence: evidence.pop("fit_state") and None),
    }


@call(
    "evidence.ordinary_row_edits",
    "format-12 scalar rows edited: covariate moments removed, impossible, or another role",
)
def evidence_ordinary_row_edits():
    rows = exported(
        units(), [mean_metric(decision_method=CUPED), ratio_metric(decision_method=CUPED)]
    )
    metrics = [mean_metric(), ratio_metric()]

    def edited(metric: str = "revenue", arm: str | None = C, **changes: Any) -> Any:
        return replay(
            [
                dict(row, **changes)
                if row["metric"] == metric and arm in (None, row["group_id"])
                else row
                for row in rows
            ],
            metrics,
        )

    return {
        "unedited": replay(rows, metrics),
        "columns": sorted(rows[0]),
        "covariate_moments_removed": edited(
            arm=None, ref_x=None, cx1=None, cx2=None, cxy=None, x_role=None
        ),
        "covariate_moments_removed_one_arm": edited(
            ref_x=None, cx1=None, cx2=None, cxy=None, x_role=None
        ),
        "partial_covariate_family": edited(cxy=None),
        "cross_moment_impossible": edited(cxy=1e9),
        "covariate_scatter_negative": edited(cx2=-1.0),
        "covariate_scatter_zero_both_arms": edited(arm=None, cx2=0.0, cxy=0.0, cx1=0.0),
        "covariate_scatter_zero_one_arm": edited(cx2=0.0, cxy=0.0, cx1=0.0),
        "x_role_uptake": edited(arm=None, x_role="uptake"),
        "x_role_missing": edited(arm=None, x_role=None),
        "ratio_denominator_cross_removed": edited("revenue_per_order", arm=None, cxden=None),
        "ratio_denominator_cross_impossible": edited("revenue_per_order", cxden=1e9),
        "ratio_third_moment_removed": edited("revenue_per_order", cden3=None),
        "count_changed": edited(n=7),
        "format_11": replay([dict(row, moments_format=11) for row in rows], metrics),
        "format_10": replay(
            [
                dict(row, moments_format=10, source_identity=None, assignment_counts=None)
                for row in rows
            ],
            metrics,
        ),
        "format_8": replay([dict(row, moments_format=8) for row in rows], metrics),
        "no_format": replay(
            [{k: v for k, v in row.items() if k != "moments_format"} for row in rows], metrics
        ),
    }


@call(
    "evidence.rows_without_provenance",
    "format 10 and 11 rows with no saved plan or source: an anonymous covariate serves one scalar request",
)
def evidence_rows_without_provenance():
    exported_rows = exported(
        units(), [mean_metric(decision_method=CUPED), ratio_metric(decision_method=CUPED)]
    )
    other = Method.cuped(covariates=PRE_ORDERS, name="orders_history")
    plan = AnalysisPlan(primary="revenue", secondaries=("revenue_per_order",))
    out = {}
    for version in (10, 11):
        rows = [
            dict(
                row,
                moments_format=version,
                source_identity=None,
                assignment_counts=None,
                decision_plan=None,
            )
            for row in exported_rows
        ]

        def bound(*metrics: MetricSpec, rows: Any = rows, **more: Any) -> Any:
            return replay(rows, [*metrics], design=HALF, **{"plan": plan, **more})

        out[f"format_{version}"] = {
            "without_a_plan": replay(rows, [mean_metric(decision_method=CUPED), ratio_metric()]),
            "unadjusted": bound(mean_metric(), ratio_metric()),
            "one_scalar_request": bound(
                mean_metric(decision_method=CUPED), ratio_metric(decision_method=CUPED)
            ),
            "scalar_under_another_covariate_name": bound(
                mean_metric(decision_method=other), ratio_metric()
            ),
            "scalar_with_another_policy": bound(
                mean_metric(
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(
                            name="pre_revenue", kind="continuous", missing="impute"
                        )
                    )
                ),
                ratio_metric(),
            ),
            "two_scalar_requests": bound(
                mean_metric(decision_method=CUPED, sensitivity_methods=(other,)), ratio_metric()
            ),
            "one_recipe_two_labels": bound(
                mean_metric(
                    decision_method=CUPED,
                    sensitivity_methods=(Method.cuped(covariates=PRE, name="again"),),
                ),
                ratio_metric(),
            ),
            "mixed_request": bound(mean_metric(decision_method=multi(PRE)), ratio_metric()),
            "scalar_at_run": bound(
                mean_metric(), ratio_metric(), reading={"run_options": {"decision_method": CUPED}}
            ),
            "covariate_moments_removed": bound(
                mean_metric(decision_method=CUPED),
                ratio_metric(),
                rows=[
                    dict(row, ref_x=None, cx1=None, cx2=None, cxy=None, cxden=None, x_role=None)
                    for row in rows
                ],
            ),
        }
    return out


# --------------------------------------------------------------------------------------
# ingress.*: the same per-unit data through every public way in that this lane covers.
# --------------------------------------------------------------------------------------


def panel_of(frame: pl.DataFrame, days: int = 3, *, vary: str | None = None) -> pl.DataFrame:
    """Each unit's row split over ``days`` dated rows; ``vary`` names a column that then differs by day."""
    parts = []
    for day in range(days):
        share = (day + 1) / (days * (days + 1) / 2)
        parts.append(
            frame.with_columns(
                (pl.date(2025, 1, 1) + pl.duration(days=day)).alias("ds"),
                (pl.col("revenue") * share).alias("revenue"),
                pl.when(pl.lit(day == 0)).then(pl.col("orders")).otherwise(0.0).alias("orders"),
                *([(pl.col(vary) + float(day)).alias(vary)] if vary else []),
            )
        )
    return pl.concat(parts)


def panel(frame: Any, metrics: Any, *, reading: Mapping[str, Any] | None = None, **more: Any):
    binding = {"shape": "panel", "unit": "user_id", "group": "variant", "date": "ds", "control": C}
    binding.update(more)
    if "design" in binding:
        binding.pop("control")
    return analyze(frame, reading=reading, metrics=metrics, **binding)


INGRESS_METRICS = [
    mean_metric(
        decision_method=CUPED, sensitivity_methods=(multi(PRE, COUNTRY, name="mixed"), UNADJUSTED)
    ),
    ratio_metric(decision_method=CUPED, sensitivity_methods=(multi(PRE, COUNTRY, name="mixed"),)),
]


@call(
    "ingress.same_units_every_path",
    "one set of units as a summary, a panel, an exported cube and a cube of the panel",
)
def ingress_same_units_every_path():
    frame = units()
    dated = panel_of(frame)
    replay_metrics = [mean_metric(), ratio_metric()]
    return {
        "summary": summary(frame, INGRESS_METRICS),
        "panel": panel(dated, INGRESS_METRICS),
        "moments_of_summary": replay(exported(frame, INGRESS_METRICS), replay_metrics),
        "moments_of_panel": attempt(
            lambda: replay(
                exported(dated, INGRESS_METRICS, shape="panel", date="ds"), replay_metrics
            )
        ),
    }


@call(
    "ingress.frozen_prediction",
    "the CUPAC table: one score per unit as a summary, repeated on a panel, and replayed",
)
def ingress_frozen_prediction():
    frame = pl.from_pandas(cupac_units())
    prediction = CupedCovariate(name="prediction", kind="continuous", missing="refuse")
    binding = cupac_binding(prediction)
    dated = pl.concat(
        [
            frame.with_columns(
                (pl.date(2025, 1, 1) + pl.duration(days=day)).alias("ds"),
                (pl.col("revenue") / 2).alias("revenue"),
                pl.when(pl.lit(day == 0)).then(pl.col("sessions")).otherwise(0).alias("sessions"),
            )
            for day in range(2)
        ]
    )
    varying = dated.with_columns(
        pl.when((pl.col("user_id") == "c2") & (pl.col("ds") == pl.date(2025, 1, 2)))
        .then(pl.col("prediction") + 1.0)
        .otherwise(pl.col("prediction"))
        .alias("prediction")
    )
    replay_metrics = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(
            name="revenue_per_session", type="ratio", numerator="revenue", denominator="sessions"
        ),
    ]
    panel_binding = {**binding, "shape": "panel", "date": "ds"}
    return {
        "summary": analyze(frame, **binding),
        "panel": analyze(dated, **panel_binding),
        "panel_score_varies": analyze(varying, **panel_binding),
        "panel_score_varies_imputed": analyze(
            varying,
            **{
                **cupac_binding(
                    CupedCovariate(name="prediction", kind="continuous", missing="impute")
                ),
                "shape": "panel",
                "date": "ds",
            },
        ),
        "moments": attempt(
            lambda: replay(export_rows(*from_frame(frame, **binding)), replay_metrics, design=HALF)
        ),
        "moments_export_rows": attempt(lambda: export_rows(*from_frame(frame, **binding))),
    }


@call(
    "ingress.panel_rules",
    "panel CUPED: a covariate that varies, windowed and retention metrics, conversion, missing days",
)
def ingress_panel_rules():
    frame = units(120, 7)
    dated = panel_of(frame)
    gaps = dated.filter(~((pl.int_range(pl.len()) % 7 == 0) & (pl.col("ds") > pl.date(2025, 1, 1))))
    scalar = {"decision_method": CUPED, "sensitivity_methods": (UNADJUSTED,)}
    return {
        "covariate_varies_scalar": panel(
            panel_of(frame, vary="pre_revenue"), [mean_metric(**scalar)]
        ),
        "covariate_varies_mixed": panel(
            panel_of(frame, vary="pre_revenue"),
            [mean_metric(decision_method=multi(PRE), sensitivity_methods=(UNADJUSTED,))],
        ),
        "category_varies": panel(
            dated.with_columns(
                pl.when((pl.col("ds") == pl.date(2025, 1, 2)) & (pl.int_range(pl.len()) % 5 == 0))
                .then(pl.lit("MX"))
                .otherwise(pl.col("country"))
                .alias("country")
            ),
            [mean_metric(decision_method=multi(COUNTRY))],
        ),
        "covariate_missing_on_some_days": panel(
            with_nulls(dated, "pre_revenue", 4), [mean_metric(**scalar)]
        ),
        "covariate_missing_for_whole_units": {
            policy: panel(
                panel_of(with_nulls(frame, "pre_revenue", 9)),
                [
                    mean_metric(
                        decision_method=Method.cuped(
                            covariates=CupedCovariate(
                                name="pre_revenue", kind="continuous", missing=policy
                            )
                        ),
                        sensitivity_methods=(UNADJUSTED,),
                    )
                ],
            )
            for policy in ("refuse", "zero", "impute")
        },
        "windowed_mean": panel(dated, [MetricSpec(name="revenue", window_days=2, **scalar)]),
        "retention": panel(
            dated, [MetricSpec(name="converted", type="retention", threshold_days=1, **scalar)]
        ),
        "retention_without_cuped": panel(
            dated.with_columns(pl.date(2025, 1, 1).alias("enrolled")),
            [MetricSpec(name="converted", type="retention", threshold_days=1)],
            exposure_date="enrolled",
        ),
        "conversion": panel(dated, [conversion_metric(**scalar)]),
        "units_with_missing_days": panel(gaps, INGRESS_METRICS),
        "absent_covariate": panel(
            dated, [mean_metric(decision_method=Method.cuped(covariates="nope"))]
        ),
        "text_covariate": panel(
            dated, [mean_metric(decision_method=Method.cuped(covariates="country"))]
        ),
        "covariate_is_the_date": panel(
            dated, [mean_metric(decision_method=Method.cuped(covariates="ds"))]
        ),
        "sequential_scalar": panel(
            dated.with_columns(pl.date(2025, 1, 1).alias("enrolled")),
            [mean_metric(decision_method=CUPED)],
            design=HALF,
            plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
            experiment_id="exp",
            exposure_date="enrolled",
        ),
        "sequential_windowed_scalar": panel(
            dated.with_columns(pl.date(2025, 1, 1).alias("enrolled")),
            [MetricSpec(name="revenue", window_days=2, decision_method=CUPED)],
            design=HALF,
            plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
            experiment_id="exp",
            exposure_date="enrolled",
        ),
    }


@call("ingress.switchback_refuses", "from_switchback_frame refuses a CUPED method")
def ingress_switchback_refuses():
    rows = [
        {
            "unit": f"u{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": (C, T)[(unit + cycle + period) % 2],
            "revenue": 10.0 + unit + 0.5 * cycle + period,
            "pre_revenue": 9.0 + unit,
        }
        for unit in range(4)
        for cycle in range(4)
        for period in range(2)
    ]
    roles = {"unit": "unit", "cycle": "cycle", "period": "period", "step": "step", "group": "group"}
    assignment = increment.estimators.SwitchbackAssignment(
        sequence=increment.estimators.IndependentBernoulliOrder(probability_ct=0.5),
        window=increment.estimators.SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )

    def bind(metric: MetricSpec) -> Any:
        return increment.from_switchback_frame(
            pl.DataFrame(rows),
            **roles,
            metrics=[metric],
            identification=Randomized(control_group=C, allocation={C: 0.5, T: 0.5}),
            assignment=assignment,
        )

    return refusals(
        {
            "scalar": lambda: bind(
                mean_metric(decision_method=Method.cuped(covariates="pre_revenue"))
            ),
            "mixed": lambda: bind(mean_metric(decision_method=multi("pre_revenue"))),
            "scalar_sensitivity": lambda: bind(
                mean_metric(sensitivity_methods=(Method.cuped(covariates="pre_revenue"),))
            ),
            "unadjusted_binds": lambda: type(bind(mean_metric())).__name__,
        }
    )


# --------------------------------------------------------------------------------------
# backend.*: each dataframe library, in and out.
# --------------------------------------------------------------------------------------


@call(
    "backend.libraries",
    "polars, pandas and pyarrow in; each as the output frame; unsupported inputs",
)
def backend_libraries():
    frame = with_nulls(units(), "pre_revenue", 9)
    imputed = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    metrics = [
        mean_metric(
            decision_method=Method.cuped(covariates=imputed),
            sensitivity_methods=(
                multi(
                    imputed.model_copy(update={"missing": "impute-indicator"}),
                    COUNTRY,
                    name="mixed",
                ),
            ),
        ),
        ratio_metric(decision_method=Method.cuped(covariates=imputed)),
    ]
    as_pandas = frame.to_pandas()
    inputs = {
        "polars": frame,
        "pandas": as_pandas,
        "pandas_nan": as_pandas.assign(pre_revenue=as_pandas["pre_revenue"].astype(float)),
        "pandas_categorical": as_pandas.assign(country=as_pandas["country"].astype("category")),
        "pyarrow": frame.to_arrow(),
    }
    out = {}
    for label, data in inputs.items():
        for backend in ("polars", "pandas", "pyarrow"):
            out[f"in:{label}:out:{backend}"] = summary(data, metrics, reading={"backend": backend})
    out["in:polars_lazy"] = summary(frame.lazy(), metrics)
    out["in:rows"] = summary(frame.to_dicts(), metrics)
    out["in:columns"] = summary(frame.to_dict(as_series=False), metrics)
    out["in:polars:out:unknown"] = summary(frame, metrics, reading={"backend": "numpy"})
    out["in:polars_categorical"] = summary(
        frame.with_columns(pl.col("country").cast(pl.Categorical)), metrics
    )
    out["in:polars_enum"] = summary(
        frame.with_columns(pl.col("country").cast(pl.Enum(list(COUNTRIES)))), metrics
    )
    return out


# --------------------------------------------------------------------------------------
# edge.*: numeric edges and input order.
# --------------------------------------------------------------------------------------


def shuffled(frame: pl.DataFrame, seed: int) -> pl.DataFrame:
    order = list(range(frame.height))
    random.Random(seed).shuffle(order)
    return frame[order]


@call("edge.row_order", "the same units in three row orders, and arms listed in another order")
def edge_row_order():
    frame = units()
    return {
        "as_built": summary(frame, SCALAR_AND_MIXED),
        "reversed": summary(frame.reverse(), SCALAR_AND_MIXED),
        "shuffled": summary(shuffled(frame, 5), SCALAR_AND_MIXED),
        "sorted_by_arm_treatment_first": summary(
            frame.sort("variant", descending=True), SCALAR_AND_MIXED
        ),
        "sorted_by_covariate": summary(frame.sort("pre_revenue"), SCALAR_AND_MIXED),
    }


@call(
    "edge.large_offsets",
    "a covariate and an outcome at offsets of 1e9 and 1e15; a covariate rescaled",
)
def edge_large_offsets():
    frame = units()
    out = {}
    for label, change in (
        ("covariate_plus_1e9", {"pre_revenue": pl.col("pre_revenue") + 1e9}),
        ("covariate_plus_1e15", {"pre_revenue": pl.col("pre_revenue") + 1e15}),
        ("covariate_times_1e12", {"pre_revenue": pl.col("pre_revenue") * 1e12}),
        ("covariate_times_1e-12", {"pre_revenue": pl.col("pre_revenue") * 1e-12}),
        ("covariate_negated", {"pre_revenue": -pl.col("pre_revenue")}),
        ("outcome_plus_1e9", {"revenue": pl.col("revenue") + 1e9}),
        ("outcome_plus_1e15", {"revenue": pl.col("revenue") + 1e15}),
        (
            "both_plus_1e12",
            {"revenue": pl.col("revenue") + 1e12, "pre_revenue": pl.col("pre_revenue") + 1e12},
        ),
    ):
        out[label] = summary(
            frame.with_columns(**change), [mean_metric(**BOTH), ratio_metric(**BOTH)]
        )
    return out


@call(
    "edge.integers_and_decimals",
    "neighbouring integers above 2**53, decimal columns, integer and boolean covariates",
)
def edge_integers_and_decimals():
    frame = units(60, 7)
    big = 2**53
    position = pl.int_range(pl.len())
    integers = frame.with_columns(
        (pl.lit(big) + position % 5).cast(pl.Int64).alias("big_pre"),
        (pl.lit(big) + position % 7 + pl.when(pl.col("variant") == T).then(2).otherwise(0))
        .cast(pl.Int64)
        .alias("big_revenue"),
        (pl.col("pre_revenue") * 100).round().cast(pl.Int64).alias("pre_cents"),
    )
    decimals = pl.DataFrame(
        {
            "user_id": frame["user_id"],
            "variant": frame["variant"],
            "revenue": [Decimal(f"{value:.4f}") for value in frame["revenue"].to_list()],
            "orders": [Decimal(int(value)) for value in frame["orders"].to_list()],
            "pre_revenue": [Decimal(f"{value:.4f}") for value in frame["pre_revenue"].to_list()],
        }
    )
    scalar = lambda name: Method.cuped(covariates=name)  # noqa: E731
    return {
        "integer_covariate_above_2**53": summary(
            integers,
            [
                mean_metric(
                    decision_method=scalar("big_pre"),
                    sensitivity_methods=(multi("big_pre"), UNADJUSTED),
                )
            ],
        ),
        "integer_outcome_above_2**53": summary(
            integers,
            [
                MetricSpec(
                    name="big_revenue",
                    decision_method=scalar("pre_revenue"),
                    sensitivity_methods=(multi("pre_revenue"), UNADJUSTED),
                )
            ],
        ),
        "both_above_2**53": summary(
            integers,
            [
                MetricSpec(
                    name="big_revenue",
                    decision_method=scalar("big_pre"),
                    sensitivity_methods=(multi("big_pre"),),
                )
            ],
        ),
        "integer_cents_covariate": summary(
            integers, [mean_metric(decision_method=scalar("pre_cents"))]
        ),
        "decimal_columns": summary(decimals, [mean_metric(**BOTH), ratio_metric(**BOTH)]),
        "float_columns_same_values": summary(
            decimals.with_columns(pl.col("revenue", "orders", "pre_revenue").cast(pl.Float64)),
            [mean_metric(**BOTH), ratio_metric(**BOTH)],
        ),
    }


@call("edge.magnitudes", "values near overflow and underflow in the covariate and in the outcome")
def edge_magnitudes():
    frame = units(60, 7)
    out = {}
    for label, change in (
        ("covariate_1e150", {"pre_revenue": pl.col("pre_revenue") * 1e150}),
        ("covariate_1e154", {"pre_revenue": pl.col("pre_revenue") * 1e154}),
        ("covariate_1e300", {"pre_revenue": pl.col("pre_revenue") * 1e300}),
        ("covariate_1e-150", {"pre_revenue": pl.col("pre_revenue") * 1e-150}),
        ("covariate_1e-300", {"pre_revenue": pl.col("pre_revenue") * 1e-300}),
        ("outcome_1e150", {"revenue": pl.col("revenue") * 1e150}),
        ("outcome_1e300", {"revenue": pl.col("revenue") * 1e300}),
        ("outcome_1e-300", {"revenue": pl.col("revenue") * 1e-300}),
        (
            "both_1e150",
            {"revenue": pl.col("revenue") * 1e150, "pre_revenue": pl.col("pre_revenue") * 1e150},
        ),
        (
            "outcome_1e150_covariate_1e-150",
            {"revenue": pl.col("revenue") * 1e150, "pre_revenue": pl.col("pre_revenue") * 1e-150},
        ),
    ):
        out[label] = summary(
            frame.with_columns(**change), [mean_metric(**BOTH), ratio_metric(**BOTH)]
        )
    return out


@call(
    "edge.no_variance",
    "an outcome that equals the covariate, a perfectly predicted outcome, no noise in one arm",
)
def edge_no_variance():
    frame = units(60, 7)
    exact = frame.with_columns((3.0 + 2.0 * pl.col("pre_revenue")).alias("revenue"))
    exact_with_effect = frame.with_columns(
        (
            3.0
            + 2.0 * pl.col("pre_revenue")
            + pl.when(pl.col("variant") == T).then(1.0).otherwise(0.0)
        ).alias("revenue")
    )
    binary = frame.with_columns(
        (pl.col("pre_revenue") > 20.0).cast(pl.Float64).alias("pre_revenue")
    )
    return {
        "outcome_linear_in_covariate": summary(exact, [mean_metric(**BOTH), ratio_metric(**BOTH)]),
        "outcome_linear_with_effect": summary(
            exact_with_effect, [mean_metric(**BOTH), ratio_metric(**BOTH)]
        ),
        "ratio_numerator_proportional_to_denominator": summary(
            frame.with_columns((3.0 * pl.col("orders")).alias("revenue")), [ratio_metric(**BOTH)]
        ),
        "binary_covariate": summary(binary, three_kinds(**BOTH)),
        "conversion_equals_binary_covariate": summary(
            binary.with_columns(pl.col("pre_revenue").cast(pl.Int64).alias("converted")),
            [conversion_metric(**BOTH)],
        ),
        "two_distinct_covariate_values_per_arm": summary(
            frame.with_columns((pl.int_range(pl.len()) % 2).cast(pl.Float64).alias("pre_revenue")),
            [mean_metric(**BOTH)],
        ),
    }


# --------------------------------------------------------------------------------------
# combo.*: one call for each combination with another unit that the guides document.
# --------------------------------------------------------------------------------------


def breakout_frame(experiment: Any, reader: Any, backend: str = "polars") -> Any:
    view = increment.View.breakout(())
    result = run(experiment.with_views(view), reader, views=(view,))

    def metadata() -> Any:
        """The view's metadata without ``captures[*].snapshot_id``, a fresh random id on every run."""
        recorded = norm(result.readout(view).metadata)
        for capture in recorded.get("captures", ()):
            capture.pop("snapshot_id", None)
        return recorded

    return {
        "readout": attempt(lambda: result.readout(view).to_frame(backend=backend)),
        "metadata": attempt(metadata),
    }


def segments(frame: Any, metrics: Any, **more: Any) -> Any:
    binding = {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "control": C,
        "breakouts": ["country"],
    }
    binding.update(more)
    try:
        experiment, reader = from_frame(frame, metrics=metrics, **binding)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    try:
        return breakout_frame(experiment, reader)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}


@call(
    "combo.breakouts",
    "segments: scalar and mixed CUPED fitted in each segment; a refusal in one segment only",
)
def combo_breakouts():
    frame = units(480, 7)
    us_missing = frame.with_columns(
        pl.when((pl.col("country") == "US") & (pl.int_range(pl.len()) % 5 == 0))
        .then(None)
        .otherwise(pl.col("pre_revenue"))
        .alias("pre_revenue")
    )
    metrics = [mean_metric(**BOTH), ratio_metric(decision_method=CUPED)]
    return {
        "summary": segments(frame, metrics),
        "panel": segments(panel_of(frame), metrics, shape="panel", date="ds"),
        "missing_in_one_segment": segments(us_missing, metrics),
        "missing_in_one_segment_imputed": segments(
            us_missing,
            [
                mean_metric(
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(
                            name="pre_revenue", kind="continuous", missing="impute"
                        )
                    )
                )
            ],
        ),
        "mixed_with_the_segment_column": segments(
            frame, [mean_metric(decision_method=multi(COUNTRY, DEVICE))]
        ),
        "small_segments": segments(units(60, 7), metrics),
        "summary_without_a_breakout_column": segments(frame, metrics, breakouts=()),
        "panel_without_a_breakout_column": segments(
            panel_of(frame), metrics, shape="panel", date="ds", breakouts=()
        ),
    }


@call(
    "combo.encouragement_late",
    "variance-reduction.md: CUPED on ITT and the additive LATE; compliance unadjusted",
)
def combo_encouragement_late():
    rng = np.random.default_rng(3)
    m = 2_000
    revenue_pre = rng.gamma(shape=2.0, scale=15.0, size=m)
    arm = np.where(rng.random(m) < 0.5, "treatment", "control")
    clicked = np.where(arm == "treatment", rng.random(m) < 0.6, rng.random(m) < 0.1).astype(int)
    df = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(m)],
            "variant": arm,
            "revenue": 5.0 + 0.8 * revenue_pre + 2.0 * clicked + rng.normal(0, 8, m),
            "revenue_pre": revenue_pre,
            "clicked": clicked,
        }
    )
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        exclusion_restriction=ExclusionRestriction(
            justification="The prompt only changes behavior through the click.",
        ),
    )
    covariate = CupedCovariate(name="revenue_pre", kind="continuous")
    options = {"run_options": {"estimands": ("itt", "compliance", "late")}}

    def bound(metric: MetricSpec, frame: Any = df) -> Any:
        return analyze(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=[metric],
            design=design,
            reading=options,
        )

    return {
        "as_written": bound(
            MetricSpec(name="revenue", decision_method=Method.cuped(covariates=covariate))
        ),
        "with_unadjusted_sensitivity": bound(
            MetricSpec(
                name="revenue",
                decision_method=Method.cuped(covariates=covariate),
                sensitivity_methods=(UNADJUSTED,),
            )
        ),
        "covariate_predicts_uptake": bound(
            MetricSpec(
                name="revenue",
                decision_method=Method.cuped(covariates="uptake_score"),
                sensitivity_methods=(UNADJUSTED,),
            ),
            df.with_columns(
                (pl.col("clicked") * 10.0 + pl.col("revenue_pre") * 0.01).alias("uptake_score")
            ),
        ),
        "missing_covariate_refused": bound(
            MetricSpec(
                name="revenue",
                decision_method=Method.cuped(covariates=covariate),
                sensitivity_methods=(UNADJUSTED,),
            ),
            with_nulls(df, "revenue_pre", 50),
        ),
    }


@call(
    "combo.clustered_encouragement",
    "variance-reduction.md: the clustered example, and the CUPED refusal beside it",
)
def combo_clustered_encouragement():
    rng = np.random.default_rng(5)
    k, m = 30, 20
    store_effect = rng.normal(0.0, 1.5, 2 * k)
    store = np.repeat(np.arange(2 * k), m)
    arm = np.where(store % 2 == 0, "control", "treatment")[store]
    took = np.where(arm == "treatment", rng.random(k * m * 2) < 0.55, 0).astype(int)
    revenue = 20 + store_effect[store] + 6.0 * took + rng.normal(0, 5, 2 * k * m)
    df = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(2 * k * m)],
            "variant": arm,
            "store_id": [f"s{s}" for s in store],
            "revenue": revenue,
            "took": took,
            "revenue_pre": revenue - 6.0 * took + rng.normal(0, 2, 2 * k * m),
        }
    )
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="took"),
        exclusion_restriction=ExclusionRestriction(
            justification="The banner only changes behavior through the click.",
        ),
        one_sided=True,
    )
    options = {"run_options": {"estimands": ("itt", "compliance", "late")}}
    common = {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "design": design,
        "cluster": "store_id",
    }
    return {
        "as_written": analyze(df, metrics={"revenue": "mean"}, reading=options, **common),
        "with_cuped": analyze(
            df,
            metrics=[
                MetricSpec(name="revenue", decision_method=Method.cuped(covariates="revenue_pre"))
            ],
            reading=options,
            **common,
        ),
    }


def sequential_frame(n: int = 240, seed: int = 7) -> pl.DataFrame:
    return units(n, seed).with_columns(pl.int_range(pl.len()).alias("enrolled_on"))


def sequential_binding(metrics: Any, primary: str, **spec: Any) -> dict[str, Any]:
    return {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "design": HALF,
        "metrics": metrics,
        "plan": AnalysisPlan(
            primary=primary, inference=InferenceSpec(kind="asymptotic_mean", **spec)
        ),
        "experiment_id": "exp",
        "exposure_date": "enrolled_on",
    }


@call(
    "combo.sequential_refit",
    "variance-reduction.md: asymptotic_mean refits the coefficient; mean and ratio; imbalance check",
)
def combo_sequential_refit():
    frame = sequential_frame()
    revenue_pre = CupedCovariate(name="pre_revenue", kind="continuous")
    spec = MetricSpec(name="revenue", decision_method=Method.cuped(covariates=revenue_pre))
    shifted_frame = frame.with_columns(
        pl.when(pl.col("variant") == T)
        .then(pl.col("pre_revenue") + 6.0)
        .otherwise(pl.col("pre_revenue"))
        .alias("pre_revenue")
    )
    return {
        "mean": analyze(frame, reading={"cells": True}, **sequential_binding([spec], "revenue")),
        "ratio": analyze(
            frame, **sequential_binding([ratio_metric(decision_method=CUPED)], "revenue_per_order")
        ),
        "mean_and_ratio": analyze(
            frame,
            **{
                **sequential_binding([spec, ratio_metric(decision_method=CUPED)], "revenue"),
                "plan": AnalysisPlan(
                    primary="revenue",
                    secondaries=("revenue_per_order",),
                    inference=InferenceSpec(kind="asymptotic_mean"),
                ),
            },
        ),
        "expected_sample_size": analyze(
            frame, **sequential_binding([spec], "revenue", expected_decision_sample_size=400)
        ),
        "constant_covariate": analyze(
            frame.with_columns(pl.lit(4.0).alias("pre_revenue")),
            **sequential_binding([spec], "revenue"),
        ),
        "shifted_covariate": analyze(shifted_frame, **sequential_binding([spec], "revenue")),
        "missing_covariate_refused": analyze(
            with_nulls(frame, "pre_revenue", 9), **sequential_binding([spec], "revenue")
        ),
        "missing_covariate_imputed": analyze(
            with_nulls(frame, "pre_revenue", 9),
            **sequential_binding(
                [
                    MetricSpec(
                        name="revenue",
                        decision_method=Method.cuped(
                            covariates=CupedCovariate(
                                name="pre_revenue", kind="continuous", missing="impute"
                            )
                        ),
                    )
                ],
                "revenue",
            ),
        ),
        "missing_covariate_zero_filled": analyze(
            with_nulls(frame, "pre_revenue", 9),
            **sequential_binding(
                [
                    MetricSpec(
                        name="revenue",
                        decision_method=Method.cuped(
                            covariates=CupedCovariate(
                                name="pre_revenue", kind="continuous", missing="zero"
                            )
                        ),
                    )
                ],
                "revenue",
            ),
        ),
        "unadjusted_sensitivity": analyze(
            frame,
            **sequential_binding(
                [
                    MetricSpec(
                        name="revenue",
                        decision_method=Method.cuped(covariates=revenue_pre),
                        sensitivity_methods=(UNADJUSTED,),
                    )
                ],
                "revenue",
            ),
        ),
        "scalar_sensitivity_other_label": analyze(
            frame,
            **sequential_binding(
                [
                    MetricSpec(
                        name="revenue",
                        decision_method=Method.cuped(covariates=revenue_pre),
                        sensitivity_methods=(Method.cuped(covariates=revenue_pre, name="again"),),
                    )
                ],
                "revenue",
            ),
        ),
        "unadjusted_decides_scalar_sensitivity": analyze(
            frame,
            **sequential_binding(
                [
                    MetricSpec(
                        name="revenue", decision_method=UNADJUSTED, sensitivity_methods=(CUPED,)
                    )
                ],
                "revenue",
            ),
        ),
        "conversion": analyze(
            frame, **sequential_binding([conversion_metric(decision_method=CUPED)], "converted")
        ),
    }


@call(
    "combo.sequential_predeclared",
    "variance-reduction.md: a coefficient and centre fitted on pre-period data",
)
def combo_sequential_predeclared():
    from increment.estimators import fit_predeclared_adjustment

    pre_period = units(200, 99).rename(
        {"revenue": "revenue_pre_window", "pre_revenue": "revenue_earlier_window"}
    )

    def fitted(**changes: Any) -> Any:
        options = {
            "unit": "user_id",
            "group": "variant",
            "control": "control",
            "metric": "revenue_pre_window",
            "covariate": "revenue_earlier_window",
        }
        options.update(changes)
        return fit_predeclared_adjustment(
            changes.pop("frame", pre_period), **{k: v for k, v in options.items() if k != "frame"}
        )

    frame = sequential_frame()
    spec = MetricSpec(
        name="revenue",
        decision_method=Method.cuped(
            covariates=CupedCovariate(name="pre_revenue", kind="continuous")
        ),
    )
    out = {"adjustment": attempt(fitted)}
    out["run"] = attempt(
        lambda: analyze(
            frame, **sequential_binding([spec], "revenue", adjustments={"revenue": fitted()})
        )
    )
    out["refit_for_comparison"] = analyze(frame, **sequential_binding([spec], "revenue"))
    out["ratio_metric"] = attempt(
        lambda: analyze(
            frame,
            **sequential_binding(
                [ratio_metric(decision_method=CUPED)],
                "revenue_per_order",
                adjustments={"revenue_per_order": fitted()},
            ),
        )
    )
    out["adjustment_for_unknown_metric"] = attempt(
        lambda: analyze(
            frame, **sequential_binding([spec], "revenue", adjustments={"basket": fitted()})
        )
    )
    out["fit_refusals"] = refusals(
        {
            "absent_covariate": lambda: fitted(covariate="nope"),
            "absent_metric": lambda: fitted(metric="nope"),
            "constant_covariate": lambda: fitted(
                frame=pre_period.with_columns(pl.lit(1.0).alias("revenue_earlier_window"))
            ),
            "missing_covariate": lambda: fitted(
                frame=with_nulls(pre_period, "revenue_earlier_window", 9)
            ),
            "unknown_control": lambda: fitted(control="holdout"),
            "one_arm": lambda: fitted(frame=pre_period.filter(pl.col("variant") == C)),
            "pandas": lambda: fitted(frame=pre_period.to_pandas()),
        }
    )
    return out


@call(
    "combo.priors",
    "an informative prior beside scalar and mixed CUPED: the posterior each row carries",
)
def combo_priors():
    normal = increment.estimators.Normal(mu=0.0, sigma=0.1)
    return {
        "per_metric": summary(
            units(),
            [
                MetricSpec(name="revenue", prior=normal, **BOTH),
                MetricSpec(
                    name="revenue_per_order",
                    type="ratio",
                    numerator="revenue",
                    denominator="orders",
                    prior=normal,
                    **BOTH,
                ),
                MetricSpec(name="converted", type="conversion", prior=normal, **BOTH),
            ],
        ),
        "call_wide": summary(
            units(), three_kinds(**BOTH), reading={"run_options": {"prior": normal}}
        ),
    }


@call("combo.winsorization", "a fixed cap with scalar and mixed CUPED; a percentile cap refuses")
def combo_winsorization():
    frame = units()
    fixed = increment.Winsorization(upper_value=25.0)
    two_sided = increment.Winsorization(lower_value=18.0, upper_value=25.0)
    percentile = increment.Winsorization(upper_percentile=0.95)
    return {
        "fixed_upper": summary(frame, [MetricSpec(name="revenue", winsorization=fixed, **BOTH)]),
        "fixed_both": summary(frame, [MetricSpec(name="revenue", winsorization=two_sided, **BOTH)]),
        "percentile_scalar": summary(
            frame,
            [
                MetricSpec(
                    name="revenue",
                    winsorization=percentile,
                    decision_method=CUPED,
                    sensitivity_methods=(UNADJUSTED,),
                )
            ],
        ),
        "percentile_mixed": summary(
            frame,
            [MetricSpec(name="revenue", winsorization=percentile, decision_method=multi(PRE))],
        ),
        "fixed_replayed_from_moments": attempt(
            lambda: replay(
                exported(frame, [MetricSpec(name="revenue", winsorization=fixed, **BOTH)]),
                [MetricSpec(name="revenue", winsorization=fixed)],
            )
        ),
    }


@call(
    "combo.multiplicity",
    "CUPED decisions in a corrected family; an unavailable decision cell stays a non-rejection",
)
def combo_multiplicity():
    frame = units()
    plan = AnalysisPlan(
        primary="revenue",
        secondaries=("revenue_per_order", "converted"),
        view_multiplicity=increment.MultiplicitySpec(correction="bh", q=0.1),
    )
    metrics = three_kinds(decision_method=CUPED, sensitivity_methods=(multi(PRE), UNADJUSTED))
    return {
        "corrected_family": summary(frame, metrics, design=HALF, plan=plan),
        "decision_cell_unavailable": summary(
            with_nulls(frame, "pre_revenue", 9), metrics, design=HALF, plan=plan
        ),
        "mixed_decides": summary(
            frame,
            three_kinds(decision_method=multi(PRE, COUNTRY), sensitivity_methods=(CUPED,)),
            design=HALF,
            plan=plan,
        ),
    }


@call("combo.planning_baseline", "workflows.planning_baseline on a frame bound with CUPED methods")
def combo_planning_baseline():
    from increment.workflows import planning_baseline

    out = {}
    for label, metric in (
        ("mean_scalar", mean_metric(decision_method=CUPED)),
        ("ratio_scalar", ratio_metric(decision_method=CUPED)),
        ("conversion_scalar", conversion_metric(decision_method=CUPED)),
        ("mean_mixed", mean_metric(decision_method=multi(PRE, COUNTRY))),
        ("mean_unadjusted", mean_metric()),
    ):

        def one(metric: MetricSpec = metric):
            experiment, reader = from_frame(
                units(),
                shape="summary",
                unit="user_id",
                group="variant",
                control=C,
                metrics=[metric],
            )
            return planning_baseline(experiment, reader, metric.name)

        out[label] = attempt(one)
    return out


# --------------------------------------------------------------------------------------
# sequence.*: state carried between calls. A saved checkpoint of a monitored CUPED metric
# is continued look by look; a changed recipe or changed data must be refused.
# --------------------------------------------------------------------------------------


def monitored(
    frame: pl.DataFrame, covariate: Any = PRE, *, metric: str = "mean", **spec: Any
) -> Any:
    method = Method.cuped(covariates=covariate)
    metrics = (
        [mean_metric(decision_method=method)]
        if metric == "mean"
        else [ratio_metric(decision_method=method)]
    )
    primary = "revenue" if metric == "mean" else "revenue_per_order"
    return from_frame(frame, **sequential_binding(metrics, primary, **spec))


def look(frame: pl.DataFrame, saved: str | None, **options: Any) -> dict[str, Any]:
    """One look: bind, continue from the saved checkpoint, read, and save the next checkpoint."""
    from increment.estimators import snapshot_from_json
    from increment.workflows import capture_sequential, sequential_snapshot

    out: dict[str, Any] = {}
    try:
        experiment, reader = monitored(frame, **options)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    with reader:
        if saved is not None:
            try:
                parent = snapshot_from_json(saved)
                continued = capture_sequential(experiment, reader, finalized=True, previous=parent)
                out["continues_parent"] = continued.parent_id == parent.prefix_id
            except Exception as error:
                out["continue"] = {"$raised": raised(error)}
                return out
        out.update(read(experiment, reader))
        try:
            snapshot = sequential_snapshot(experiment, reader)
            out["saved"] = snapshot.model_dump_json()
            out["carried"] = {
                "prefix_id": snapshot.prefix_id,
                "parent_id": snapshot.parent_id,
            }
        except Exception as error:
            out["snapshot"] = {"$raised": raised(error)}
    return out


def looks(frame: pl.DataFrame, sizes: Sequence[int], **options: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    saved: str | None = None
    for index, size in enumerate(sizes, start=1):
        step = look(frame.head(size), saved, **options)
        saved = step.pop("saved", saved)
        out[f"look_{index}:units:{size}"] = step
    out["last_checkpoint"] = saved
    return out


@call(
    "sequence.monitored_mean",
    "four looks of a monitored CUPED mean, each continued from the saved checkpoint",
)
def sequence_monitored_mean():
    frame = sequential_frame(240, 7).with_columns(
        pl.when(pl.col("variant") == T)
        .then(pl.col("revenue") + 2.5)
        .otherwise(pl.col("revenue"))
        .alias("revenue")
    )
    out = looks(frame, (40, 120, 200, 240))
    out.pop("last_checkpoint")
    return out


@call(
    "sequence.monitored_ratio",
    "three looks of a monitored CUPED ratio, then the same checkpoint read twice",
)
def sequence_monitored_ratio():
    frame = sequential_frame(180, 11)
    out = looks(frame, (60, 120, 180), metric="ratio")
    saved = out.pop("last_checkpoint")
    out["look_4_same_units_again"] = look(frame, saved, metric="ratio")
    out["look_4_same_units_again"].pop("saved", None)
    return out


@call(
    "sequence.refused_continuations",
    "a continued look with another covariate, another policy, edited data, fewer units",
)
def sequence_refused_continuations():
    frame = sequential_frame(180, 11)
    first = looks(frame, (60, 120))
    saved = first.pop("last_checkpoint")
    edited = json.loads(saved)

    def strip(step: dict[str, Any]) -> dict[str, Any]:
        step.pop("saved", None)
        return step

    zero = CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
    return {
        "first_two_looks": first,
        "same_recipe": strip(look(frame, saved)),
        "other_covariate": strip(look(frame, saved, covariate=PRE_ORDERS)),
        "other_missing_policy": strip(look(frame, saved, covariate=zero)),
        "other_metric_kind": strip(look(frame, saved, metric="ratio")),
        "covariate_value_edited": strip(
            look(
                frame.with_columns(
                    pl.when(pl.int_range(pl.len()) == 3)
                    .then(pl.col("pre_revenue") + 1.0)
                    .otherwise(pl.col("pre_revenue"))
                    .alias("pre_revenue")
                ),
                saved,
            )
        ),
        "outcome_value_edited": strip(
            look(
                frame.with_columns(
                    pl.when(pl.int_range(pl.len()) == 3)
                    .then(pl.col("revenue") + 1.0)
                    .otherwise(pl.col("revenue"))
                    .alias("revenue")
                ),
                saved,
            )
        ),
        "arm_edited": strip(
            look(
                frame.with_columns(
                    pl.when(pl.int_range(pl.len()) != 3)
                    .then(pl.col("variant"))
                    .when(pl.col("variant") == C)
                    .then(pl.lit(T))
                    .otherwise(pl.lit(C))
                    .alias("variant")
                ),
                saved,
            )
        ),
        "fewer_units": strip(look(frame.head(90), saved)),
        "rows_in_another_order": strip(look(frame.reverse(), saved)),
        "early_unit_revealed_late": strip(
            look(
                frame.with_columns(
                    pl.when(pl.int_range(pl.len()) == 3)
                    .then(1000)
                    .otherwise(pl.col("enrolled_on"))
                    .alias("enrolled_on")
                ),
                saved,
            )
        ),
        "new_unit_revealed_early": strip(
            look(
                frame.with_columns(
                    pl.when(pl.int_range(pl.len()) == 150)
                    .then(-1)
                    .otherwise(pl.col("enrolled_on"))
                    .alias("enrolled_on")
                ),
                saved,
            )
        ),
        "checkpoint_not_json": strip(look(frame, saved[:-2])),
        "checkpoint_field_edited": strip(
            look(frame, json.dumps({**edited, "prefix_id": "sha256:" + "0" * 64}))
            if "prefix_id" in edited
            else {"skipped": sorted(edited)}
        ),
        "checkpoint_of_a_ratio_monitor": strip(
            look(frame, looks(frame, (60,), metric="ratio")["last_checkpoint"])
        ),
    }


# --------------------------------------------------------------------------------------
# directed.*: one behaviour each, added where the calls above saw a branch once or not at
# all. Later lanes append their directed cases here.
# --------------------------------------------------------------------------------------


@call(
    "directed.scalar_extremes",
    "scalar fits at the float limits: an infinite slope, an unrepresentable residual variance",
)
def directed_scalar_extremes():
    y = [1.0, 2.0, 4.0, 7.0]
    x = [1.0, 3.0, 2.0, 5.0]
    den = [2.0, 2.0, 3.0, 4.0]
    control = arm_stats(C, y, x, den)
    treatment = arm_stats(T, [2.0, 2.5, 5.0, 8.0], [1.5, 2.0, 2.5, 6.0], [2.0, 3.0, 3.0, 5.0])
    fit = fit_cuped([control, treatment])
    ratio = fit_ratio_cuped([control, treatment])

    def huge() -> list[ArmStats]:
        return [
            arm_stats(C, [0.0, 1e150, -1e150, 2e150], [0.0, 1e150, -1e150, 2e150]),
            arm_stats(T, [0.0, 2e150, -1e150, 1e150], [0.0, 2e150, -1e150, 1e150]),
        ]

    def tiny_x() -> list[ArmStats]:
        return [
            arm_stats(
                C, [0.0, 1e150, -1e150, 2e150], [0.0, 1e-160, -1e-160, 2e-160], [1.0, 2.0, 3.0, 4.0]
            ),
            arm_stats(
                T, [0.0, 2e150, -1e150, 1e150], [0.0, 2e-160, -1e-160, 1e-160], [1.0, 2.0, 3.0, 5.0]
            ),
        ]

    def lopsided() -> list[ArmStats]:
        """A small arm fixes two steep slopes; an arm of 1e80 units has a wide covariate."""
        return [
            arm_stats(
                C,
                [1e150, 2e150, -1e150, 3e150],
                [1.0, 2.0, -1.0, 3.0],
                [1e100, 2e100, -1e100, 3e100 + 1e101],
            ),
            ArmStats(
                study_id="direct",
                metric="m",
                group_id=T,
                n=10**80,
                ref_y=1.0,
                cy1=0.0,
                cy2=1e80,
                ref_x=0.0,
                cx1=0.0,
                cx2=1e140,
                cxy=0.0,
                x_role="covariate",
                ref_den=1.0,
                cden1=0.0,
                cden2=1e80,
                cden3=0.0,
                cyden=0.0,
                cxden=0.0,
            ),
        ]

    return refusals(
        {
            "ratio_fit_arms": lambda: [arm.group_id for arm in ratio.arms],
            "residual_var_infinite_slope": lambda: fit.residual_var(control, float("inf")),
            "residual_var_nan_slope": lambda: fit.residual_var(control, float("nan")),
            "residual_var_not_representable": lambda: (
                lambda arms: fit_cuped(arms).residual_var(arms[0], 1e10)
            )(huge()),
            "residual_var_negative_slope": lambda: fit.residual_var(control, -2.0),
            "infinite_slope_fit": lambda: scalar_view(tiny_x()),
            "infinite_slope_ratio_fit": lambda: ratio_view(tiny_x()),
            "ratio_slope_product_overflows": lambda: ratio_view(lopsided()),
            "ratio_arm_without_x_family": lambda: fit_ratio_cuped(
                [control, arm_stats(T, y, x, den, x_role="propensity")]
            ),
            "ratio_x_is_cluster_size": lambda: fit_ratio_cuped(
                [control, arm_stats(T, y, x, den, x_role="cluster_size")]
            ),
            "ratio_x_is_uptake_total": lambda: fit_ratio_cuped(
                [control, arm_stats(T, y, x, den, x_role="uptake_total")]
            ),
            "mean_x_is_cluster_size": lambda: scalar_view(
                [control, arm_stats(T, y, x, x_role="cluster_size")]
            ),
            "mean_x_role_undeclared": lambda: scalar_view(
                [control, arm_stats(T, y, x, x_role=None)]
            ),
        }
    )


@call(
    "directed.mixed_extremes",
    "mixed fits at the float limits, far-apart arm means, numpy text arrays",
)
def directed_mixed_extremes():
    base = units(60, 7)
    arms = base["variant"].to_numpy()
    y = base["revenue"].to_numpy()
    den = base["orders"].to_numpy()
    pre = base["pre_revenue"].to_numpy()
    country = base["country"].to_list()
    index = np.arange(len(y))
    treated = arms == T
    cov = {"covariates": {"pre": pre}, "kinds": {"pre": "continuous"}}

    def fit(y_: Any = y, **more: Any):
        return fit_view(
            fit_cuped_multicovariate(y_, arms, control=C, arm_order=(C, T), **{**cov, **more})
        )

    def with_covariate(values: Any, kind: str = "continuous", **more: Any):
        return fit(covariates={"pre": values}, kinds={"pre": kind}, **more)

    return refusals(
        {
            "treatment_mean_three_times_control": lambda: fit(np.where(treated, 3.0 * y, y)),
            "ratio_far_apart": lambda: fit(
                None, numerator=np.where(treated, 5.0 * y, y), denominator=den
            ),
            "outcome_near_overflow": lambda: fit(y * 5e306),
            "outcome_sum_overflows": lambda: fit(np.full(len(y), 1.5e308) - index * 1e300),
            "outcome_cancelling_extremes": lambda: fit(
                np.where(index % 2 == 0, 1.7e308, -1.7e308) + y
            ),
            "outcome_subnormal": lambda: fit(y * 1e-320),
            "ratio_near_overflow": lambda: fit(None, numerator=y * 5e306, denominator=den),
            "ratio_denominator_near_overflow": lambda: fit(
                None, numerator=y, denominator=den * 4e307
            ),
            "covariate_cancelling_extremes": lambda: with_covariate(
                np.where(index % 2 == 0, 1.7e308, -1.7e308)
            ),
            "covariate_near_overflow": lambda: with_covariate(pre * 8e306),
            "covariate_subnormal": lambda: with_covariate(pre * 1e-322),
            "covariate_arm_offsets_far_apart": lambda: with_covariate(
                np.where(treated, pre + 1e300, pre)
            ),
            "covariate_constant_within_each_arm": lambda: with_covariate(
                np.where(treated, 5.0, 4.0)
            ),
            "covariate_offset_over_scale_overflows": lambda: with_covariate(
                np.where(treated, 1e300, pre * 1e-12)
            ),
            "text_array_categories": lambda: with_covariate(
                np.array(country, dtype="U2"), "categorical"
            ),
            "bytes_array_categories": lambda: with_covariate(
                np.array(country, dtype="S2"), "categorical"
            ),
            "list_categories": lambda: with_covariate(country, "categorical"),
            "integer_array_covariate": lambda: with_covariate(
                base["pre_orders"].to_numpy().astype(np.int64)
            ),
            "boolean_array_covariate": lambda: with_covariate(pre > 20.0),
            "balance_of_the_control_arm": lambda: fit_cuped_multicovariate(
                y, arms, control=C, arm_order=(C, T), **cov
            ).covariate_balance(C),
        }
    )


def small_components(*, ratio: bool = False) -> Any:
    frame = even_design(10, 2).with_columns((2.0 + pl.col("x0").abs()).alias("orders"))
    return direct_fit(frame, ("x0", "x1"), ratio=ratio, return_components=True)


@call(
    "directed.fit_state_validation", "a fit state or inference summary changed before finalize_fit"
)
def directed_fit_state_validation():
    state, summary_, _ = small_components()
    ratio_state, ratio_summary, _ = small_components(ratio=True)
    replace = dataclasses.replace

    def finalized(
        state_changes: Mapping[str, Any] | None = None,
        summary_changes: Mapping[str, Any] | None = None,
        *,
        ratio: bool = False,
    ):
        s, u = (ratio_state, ratio_summary) if ratio else (state, summary_)
        return fit_view(
            finalize_fit(
                replace(s, **dict(state_changes or {})), replace(u, **dict(summary_changes or {}))
            )
        )

    def first_record(**changes: Any) -> tuple[Any, ...]:
        records = list(summary_.scaled_projected_score_squares)
        record_ = list(records[0])
        for position, value in changes.items():
            record_[int(position[1:])] = value
        return (tuple(record_), *records[1:])

    spec = summary_.projection_specs[0]
    other_identity = ("other", *state.identity[1:])
    nan = float("nan")
    return refusals(
        {
            "unchanged": lambda: finalized(),
            "state_identity_empty": lambda: finalized({"identity": ()}),
            "state_arms_repeated": lambda: finalized({"eligible_arms": (C, C)}),
            "state_arms_and_counts_differ": lambda: finalized({"eligible_arms": (C,)}),
            "state_count_zero": lambda: finalized({"counts": (0, 10)}),
            "state_smallest_arm_wrong": lambda: finalized({"n_min": 3}),
            "state_width_wrong": lambda: finalized({"p": 3}),
            "state_offsets_per_arm_wrong": lambda: finalized({"offsets": ((0.0,), (0.0,))}),
            "state_centered_means_arms_wrong": lambda: finalized({"centered_means": ((0.0, 0.0),)}),
            "state_centered_means_width_wrong": lambda: finalized(
                {"centered_means": ((0.0,), (0.0,))}
            ),
            "state_factor_shape_wrong": lambda: finalized({"triangular_factor": ((1.0,),)}),
            "state_slopes_shape_wrong": lambda: finalized({"slopes": ((0.0,),)}),
            "state_adjusted_means_count_wrong": lambda: finalized({"adjusted_means": (1.0,)}),
            "state_scatter_shape_wrong": lambda: finalized({"within_arm_scatter": (((1.0,),),)}),
            "state_without_scatter": lambda: finalized({"within_arm_scatter": ()}),
            "state_control_not_an_arm": lambda: finalized({"control": "holdout"}),
            "state_control_none": lambda: finalized({"control": None}),
            "state_scale_zero": lambda: finalized(
                {"scales": (0.0, 0.0), "offsets": ((0.0, 1.0), (0.0, 0.0))}
            ),
            "state_offset_past_float_range": lambda: finalized(
                {"offsets": ((1.7e308, -1.7e308), (0.0, 0.0)), "scales": (1e-300, 1.0)}
            ),
            "state_numpy_scalars": lambda: finalized(
                {"n_min": np.int64(state.n_min), "p": np.int64(state.p)}
            ),
            "state_wider_than_the_region": lambda: finalized(
                {"counts": (10, 10), "n_min": 10}, {"max_leverage": 0.5}
            ),
            "ratio_denominator_support_wide": lambda: finalized(
                {"denominator_support": tuple((arm, 0.5) for arm in ratio_state.eligible_arms)},
                ratio=True,
            ),
            "summary_identities_empty": lambda: finalized(None, {"fit_identity": ()}),
            "summary_leverage_above_one": lambda: finalized(None, {"max_leverage": 1.5}),
            "summary_leverage_nan": lambda: finalized(None, {"max_leverage": nan}),
            "summary_leverage_sum_infinite": lambda: finalized(
                None, {"sum_leverage": float("inf")}
            ),
            "summary_covariance_not_square": lambda: finalized(
                None, {"adjusted_component_covariance": ((1.0, 0.0),)}
            ),
            "summary_covariance_other_size": lambda: finalized(
                None, {"adjusted_component_covariance": ((1.0,),)}
            ),
            "summary_evidence_identity_differs": lambda: finalized(
                None, {"evidence_identity": other_identity}
            ),
            "summary_of_another_fit": lambda: finalized(
                None, {"fit_identity": other_identity, "evidence_identity": other_identity}
            ),
            "summary_projection_identity_differs": lambda: finalized(
                None, {"projection_identity": (*state.identity, "some-pairs-v1")}
            ),
            "summary_s2_s4_differ": lambda: finalized(None, {"s2": summary_.s2[:-1]}),
            "summary_g_shapes_differ": lambda: finalized(None, {"g": summary_.g[:-1]}),
            "summary_component_shapes_differ": lambda: finalized(
                None, {"s2": tuple((*row, 0.0) for row in summary_.s2)}
            ),
            "summary_u_not_square": lambda: finalized(None, {"u": summary_.u[:-1]}),
            "summary_g_not_square": lambda: finalized(
                None,
                {
                    "g": tuple(
                        tuple(tuple(row[:-1] for row in matrix) for matrix in projection)
                        for projection in summary_.g
                    )
                },
            ),
            "summary_interval_overflows": lambda: finalize_fit(
                state,
                replace(summary_, scaled_projected_score_squares=first_record(_5=1e154, _6=1e308)),
            ).absolute(T),
            "ratio_projection_trace_square_zero": lambda: (
                lambda zero: finalized(
                    None,
                    {
                        "s4": tuple(
                            tuple(0.0 for _ in row) if zero[i] else row
                            for i, row in enumerate(ratio_summary.s4)
                        ),
                        "g": tuple(
                            tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                            if zero[i]
                            else p
                            for i, p in enumerate(ratio_summary.g)
                        ),
                        "g2": tuple(
                            tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                            if zero[i]
                            else p
                            for i, p in enumerate(ratio_summary.g2)
                        ),
                    },
                    ratio=True,
                )
            )([entry[0] == "ratio" for entry in ratio_summary.scaled_projected_score_squares]),
            "summary_g_dimension_differs": lambda: finalized(
                None, {"u": tuple(row[:-1] for row in summary_.u[:-1])}
            ),
            "summary_fewer_projections": lambda: finalized(
                None,
                {
                    "scaled_projected_score_squares": summary_.scaled_projected_score_squares[:-1],
                    "projection_specs": summary_.projection_specs[:-1],
                },
            ),
            "summary_reductions_fewer_than_projections": lambda: finalized(
                None,
                {
                    "s2": summary_.s2[:-1],
                    "s4": summary_.s4[:-1],
                    "g": summary_.g[:-1],
                    "g2": summary_.g2[:-1],
                },
            ),
            "summary_specs_reordered": lambda: finalized(
                None, {"projection_specs": summary_.projection_specs[::-1]}
            ),
            "summary_spec_availability_flipped": lambda: finalized(
                None,
                {
                    "projection_specs": (
                        replace(spec, available=False),
                        *summary_.projection_specs[1:],
                    )
                },
            ),
            "summary_projection_unavailable": lambda: finalized(
                None,
                {
                    "scaled_projected_score_squares": first_record(_4=nan, _5=nan, _6=nan),
                    "projection_specs": (
                        replace(spec, available=False),
                        *summary_.projection_specs[1:],
                    ),
                },
            ),
            "summary_score_scale_negative": lambda: finalized(
                None, {"scaled_projected_score_squares": first_record(_5=-1.0)}
            ),
            "summary_trace_not_finite": lambda: finalized(
                None, {"s2": ((float("inf"),), *summary_.s2[1:])}
            ),
            "summary_trace_negative": lambda: finalized(None, {"s2": ((-1e6,), *summary_.s2[1:])}),
            "summary_trace_square_zero": lambda: finalized(
                None,
                {
                    "s4": tuple((0.0,) for _ in summary_.s4),
                    "g": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in summary_.g
                    ),
                    "g2": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in summary_.g2
                    ),
                },
            ),
            "summary_everything_zero": lambda: finalized(
                None,
                {
                    "s2": tuple((0.0,) for _ in summary_.s2),
                    "s4": tuple((0.0,) for _ in summary_.s4),
                    "g": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in summary_.g
                    ),
                    "g2": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in summary_.g2
                    ),
                    "scaled_projected_score_squares": tuple(
                        (*entry[:5], 0.0, 0.0) for entry in summary_.scaled_projected_score_squares
                    ),
                    "projection_specs": tuple(
                        replace(item, jacobian=tuple(0.0 for _ in item.jacobian))
                        for item in summary_.projection_specs
                    ),
                },
            ),
            "ratio_trace_square_zero": lambda: finalized(
                None,
                {
                    "s4": tuple(tuple(0.0 for _ in row) for row in ratio_summary.s4),
                    "g": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in ratio_summary.g
                    ),
                    "g2": tuple(
                        tuple(tuple(tuple(0.0 for _ in row) for row in m) for m in p)
                        for p in ratio_summary.g2
                    ),
                },
                ratio=True,
            ),
            "ratio_reduction_component_count": lambda: finalized(
                None,
                {
                    "s2": tuple(row[:1] for row in ratio_summary.s2),
                    "s4": tuple(row[:1] for row in ratio_summary.s4),
                    "g": tuple(row[:1] for row in ratio_summary.g),
                    "g2": tuple(row[:1] for row in ratio_summary.g2),
                },
                ratio=True,
            ),
            "projection_spec_without_jacobian": lambda: replace(spec, jacobian=()),
            "projection_spec_scale_zero": lambda: replace(spec, scale=0.0),
            "projection_spec_divisor_infinite": lambda: replace(spec, divisor=float("inf")),
            "merge_with_itself": lambda: summary_.merge(replace(summary_)) is summary_,
            "merge_other_identity": lambda: summary_.merge(
                replace(summary_, fit_identity=other_identity, evidence_identity=other_identity)
            ),
            "merge_other_content": lambda: summary_.merge(
                replace(summary_, sum_leverage=summary_.sum_leverage + 1.0)
            ),
            "merge_nan_leverage_sum": lambda: (
                replace(summary_, sum_leverage=nan).merge(replace(summary_, sum_leverage=nan))
                is not None
            ),
            "projection_interval_not_finite": lambda: finalize_fit(
                state,
                replace(summary_, scaled_projected_score_squares=first_record(_5=1e308, _6=1e308)),
            ).absolute(T),
        }
    )


@call(
    "directed.cells_validation",
    "categorical cells with inconsistent shapes, scatter or metadata; a merge that loses precision",
)
def directed_cells_validation():
    base = units(120, 7)
    names = ("country",)
    good = cells_of(base, names)
    ratio = cells_of(base, names, ratio=True)

    def replace(cells: Any = good, **changes: Any) -> Any:
        return dataclasses.replace(cells, **changes)

    def nested(values: Any, edit: Callable[[Any], None]) -> Any:
        mutable = json.loads(json.dumps(values))
        edit(mutable)
        return mutable

    cells_count = len(good.patterns)
    index = pl.int_range(pl.len())
    big = base.with_columns(
        pl.when(index % 2 == 0)
        .then(pl.col("revenue") + 1e15)
        .otherwise(pl.col("revenue") - 1e15)
        .alias("revenue")
    )
    return refusals(
        {
            "first_moments_arms_wrong": lambda: replace(
                centered_first_moments=good.centered_first_moments[:1]
            ),
            "cross_moments_arms_wrong": lambda: replace(
                symmetric_cross_moments=good.symmetric_cross_moments[:1]
            ),
            "references_arms_wrong": lambda: replace(outcome_references=((1.0,),)),
            "cross_moments_components_wrong": lambda: replace(
                symmetric_cross_moments=tuple(
                    (*arm, arm[0]) for arm in good.symmetric_cross_moments
                )
            ),
            "pattern_width_wrong": lambda: replace(
                patterns=tuple((*pattern, "x") for pattern in good.patterns)
            ),
            "cross_moments_not_symmetric": lambda: replace(
                ratio,
                symmetric_cross_moments=nested(
                    ratio.symmetric_cross_moments, lambda value: value[0][0][1].__setitem__(0, 9.0)
                ),
            ),
            "empty_cell_with_moments": lambda: replace(
                counts=nested(good.counts, lambda value: value[0].__setitem__(0, 0))
            ),
            "no_components": lambda: replace(
                outcome_references=(),
                outcome_exponents=(),
                centered_first_moments=((), ()),
                symmetric_cross_moments=((), ()),
            ),
            "fit_no_components": lambda: fit_categorical_cells(
                replace(
                    outcome_references=(),
                    outcome_exponents=(),
                    centered_first_moments=((), ()),
                    symmetric_cross_moments=((), ()),
                ),
                control=C,
            ),
            "fit_scatter_not_positive_semidefinite": lambda: fit_view(
                fit_categorical_cells(
                    replace(
                        ratio,
                        symmetric_cross_moments=nested(
                            ratio.symmetric_cross_moments,
                            lambda value: [
                                (arm[0][1].__setitem__(k, 9.0), arm[1][0].__setitem__(k, 9.0))
                                for arm in value
                                for k in range(cells_count)
                            ],
                        ),
                    ),
                    control=C,
                )
            ),
            "fit_denominator_mean_not_positive": lambda: fit_view(
                fit_categorical_cells(
                    cells_of(
                        base.with_columns((-pl.col("orders")).alias("orders")), names, ratio=True
                    ),
                    control=C,
                )
            ),
            "fit_one_unit_arm": lambda: fit_categorical_cells(
                cells_of(
                    base.filter((pl.col("variant") == T) | (pl.col("user_id") == "u00000")), names
                ),
                control=C,
            ),
            "fit_null_metadata_inconsistent": lambda: fit_categorical_cells(
                replace(null_metadata=(("refuse", True),)), control=C
            ),
            "covariate_wrong_length": lambda: categorical_cells(
                base["revenue"].to_numpy(),
                base["variant"].to_numpy(),
                identity=("cells",),
                control=C,
                arm_order=(C, T),
                covariates={"country": np.array(base["country"].to_list()[:-1], dtype=object)},
            ),
            "merge_precision_lost": lambda: cells_of(big.filter(index % 2 == 0), names).merge(
                cells_of(big.filter(index % 2 == 1), names)
            ),
            "merge_precision_kept": lambda: fit_view(
                fit_categorical_cells(
                    cells_of(base.filter(index % 2 == 0), names).merge(
                        cells_of(base.filter(index % 2 == 1), names)
                    ),
                    control=C,
                )
            ),
            "merge_pattern_absent_from_an_arm": lambda: (
                lambda frame: fit_view(
                    fit_categorical_cells(
                        cells_of(frame.filter(index % 2 == 0), names).merge(
                            cells_of(frame.filter(index % 2 == 1), names)
                        ),
                        control=C,
                    )
                )
            )(base.filter(~((pl.col("variant") == C) & (pl.col("country") == "GB")))),
            "merge_an_empty_arm_partition": lambda: (
                cells_of(base.filter(pl.col("variant") == C), names)
                .merge(cells_of(base.filter(pl.col("variant") == C), names))
                .counts
            ),
            "merge_many_units": lambda: (
                replace(counts=tuple(tuple(v * 10**13 for v in row) for row in good.counts))
                .merge(replace(counts=tuple(tuple(v * 10**13 for v in row) for row in good.counts)))
                .counts
            ),
        }
    )


@call("directed.envelope_shapes", "envelopes whose parts have the wrong JSON shape")
def directed_envelope_shapes():
    rows = exported(units(), SCALAR_AND_MIXED)

    def edited(edit: Callable[[dict[str, Any]], Any], kind: str | None = None) -> Any:
        return replay(edit_envelopes(rows, edit, kind=kind))

    def put(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
        return lambda body: body.update({key: value})

    def evidence(edit: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], None]:
        return lambda body: edit(body["evidence"])

    def payload(value: Any) -> Any:
        return replay(
            [dict(row, cuped_evidence=value) if row.get("cuped_evidence") else row for row in rows]
        )

    return {
        "payload_not_text": attempt(lambda: payload(5)),
        "payload_empty_text": payload(""),
        "payload_json_text": payload('"scalar"'),
        "metric_empty": edited(put("metric", "")),
        "metric_number": edited(put("metric", 7)),
        "trigger_name_empty": edited(put("trigger_name", "")),
        "trigger_name_set": edited(put("trigger_name", "checkout")),
        "trigger_name_number": edited(put("trigger_name", 3)),
        "evidence_list": edited(put("evidence", [1, 2])),
        "evidence_null": edited(put("evidence", None)),
        "method_text": edited(put("method", "cuped")),
        "method_without_reduction": edited(
            lambda body: body["method"].pop("variance_reduction") and None
        ),
        "method_unknown_field": edited(lambda body: body["method"].update(shrinkage=0.5)),
        "method_covariates_text": edited(
            lambda body: body["method"].update(covariates="pre_revenue")
        ),
        "method_covariates_null": edited(lambda body: body["method"].update(covariates=None)),
        "method_covariate_not_object": edited(
            lambda body: body["method"].update(covariates=["pre_revenue"])
        ),
        "method_unadjusted": edited(
            lambda body: body["method"].update(variance_reduction="none", covariates=None)
        ),
        "scalar_rows_not_objects": edited(
            evidence(lambda item: item.update(rows=[1, 2])), "scalar_moments"
        ),
        "scalar_rows_not_a_list": edited(
            evidence(lambda item: item.update(rows="rows")), "scalar_moments"
        ),
        "scalar_arm_not_text": edited(
            evidence(lambda item: item["rows"][0].update(group_id=5)), "scalar_moments"
        ),
        "scalar_two_covariates": edited(
            lambda body: body["method"]["covariates"].append(
                {"kind": "continuous", "missing": "refuse", "name": "pre_orders"}
            ),
            "scalar_moments",
        ),
        "categorical_with_continuous_covariate": edited(
            lambda body: body["method"]["covariates"][0].update(kind="continuous"),
            "categorical_cells",
        ),
        "categorical_counts_text": edited(
            evidence(lambda item: item.update(counts="many")), "categorical_cells"
        ),
        "categorical_patterns_number": edited(
            evidence(lambda item: item.update(patterns=5)), "categorical_cells"
        ),
        "categorical_moments_ragged": edited(
            evidence(lambda item: item["centered_first_moments"][0][0].pop()), "categorical_cells"
        ),
        "fitted_with_scalar_method": edited(
            lambda body: body["method"].update(variance_reduction="cuped"), "fitted_multicovariate"
        ),
        "fitted_extra_part": edited(
            evidence(lambda item: item.update(notes={})), "fitted_multicovariate"
        ),
    }


@call(
    "directed.fitted_wire_edits",
    "fitted evidence with wrong wire types, tags, identities and rosters",
)
def directed_fitted_wire_edits():
    method = multi(PRE, COUNTRY, name="mixed")
    rows = exported(
        units(), [mean_metric(decision_method=method), ratio_metric(decision_method=method)]
    )
    metrics = [mean_metric(), ratio_metric()]

    def edited(edit: Callable[[dict[str, Any], dict[str, Any]], Any]) -> Any:
        return replay(
            edit_envelopes(
                rows,
                lambda body: edit(
                    body["evidence"]["fit_state"], body["evidence"]["inference_summary"]
                ),
                kind="fitted_multicovariate",
            ),
            metrics,
        )

    def state(name: str, value: Any) -> Any:
        return edited(lambda fit, _: fit.update({name: value}))

    def summary_(name: str, value: Any) -> Any:
        return edited(lambda _, inference: inference.update({name: value}))

    def whole(part: str, value: Any) -> Any:
        return replay(
            edit_envelopes(
                rows,
                lambda body: body["evidence"].update({part: value}),
                kind="fitted_multicovariate",
            ),
            metrics,
        )

    def identity(position: int, value: Any) -> Any:
        def edit(fit: dict[str, Any], inference: dict[str, Any]) -> None:
            fit["identity"][position] = value
            inference["fit_identity"][position] = value
            inference["evidence_identity"][position] = value
            inference["projection_identity"][position] = value
            for spec in inference["projection_specs"]:
                spec["identity"][position] = value

        return edited(edit)

    return {
        "state_keys": attempt(
            lambda: {
                part: sorted(json.loads(row["cuped_evidence"])["evidence"][part])
                for row in rows
                if row.get("cuped_evidence")
                for part in ("fit_state", "inference_summary")
            }
        ),
        "state_identity": attempt(
            lambda: [
                json.loads(row["cuped_evidence"])["evidence"]["fit_state"]["identity"]
                for row in rows
                if row.get("cuped_evidence")
            ]
        ),
        "state_not_an_object": whole("fit_state", [1, 2]),
        "summary_not_an_object": whole("inference_summary", "summary"),
        "integer_as_text": state("p", "3"),
        "integer_as_float": state("p", 3.5),
        "boolean_as_text": state("is_ratio", "no"),
        "text_as_number": edited(lambda fit, _: fit["layout"].update(names=[1, 2])),
        "array_as_text": state("counts", "many"),
        "array_wrong_length": edited(
            lambda _, inference: inference["scaled_projected_score_squares"][0].pop()
        ),
        "float_tag_nan": state("anchor", [{"$float": "nan"}, 0.5, 0.5]),
        "float_tag_infinity": summary_("sum_leverage", {"$float": "inf"}),
        "float_tag_unknown": summary_("sum_leverage", {"$float": "huge"}),
        "float_as_text": summary_("sum_leverage", "3.0"),
        "float_as_object": summary_("sum_leverage", {"value": 3.0}),
        "layout_not_an_object": state("layout", [1]),
        "layout_field_removed": edited(lambda fit, _: fit["layout"].pop("names") and None),
        "layout_names_differ": edited(
            lambda fit, _: fit["layout"].update(names=["pre_orders", "country"])
        ),
        "layout_kinds_differ": edited(
            lambda fit, _: fit["layout"].update(kinds=["categorical", "categorical"])
        ),
        "layout_unknown_missing_level": edited(
            lambda fit, _: fit["layout"].update(
                levels=[None, ["CA", "GB", {"$categorical_missing": "other"}]]
            )
        ),
        "layout_missing_level": edited(
            lambda fit, _: fit["layout"].update(
                levels=[None, ["CA", "GB", {"$categorical_missing": "typed missing category"}]]
            )
        ),
        "spec_not_an_object": summary_("projection_specs", [1, 2]),
        "spec_identity_differs": edited(
            lambda _, inference: inference["projection_specs"][0]["identity"].__setitem__(-1, "x")
        ),
        "spec_kind_differs": edited(
            lambda _, inference: inference["projection_specs"][0].update(kind="relative")
        ),
        "union_field_wrong_type": edited(
            lambda fit, _: fit.update(denominator_support=[["control", {"value": 1}]])
        ),
        "spec_count_differs": edited(
            lambda _, inference: inference["projection_specs"].pop() and None
        ),
        "withheld_arm_without_refusal": state("withheld_arms", ["variant_b"]),
        "refusal_without_code": edited(
            lambda fit, _: fit.update(
                withheld_arms=["variant_b"], refusal_contexts=[["variant_b", [["reason", "x"]]]]
            )
        ),
        "identity_too_short": state("identity", ["warehouse-cuped-fit-v1", "revenue"]),
        "identity_arms_not_a_list": identity(6, "control"),
        "identity_unknown_schema": identity(0, "warehouse-cuped-fit-v9"),
        "identity_other_population": identity(2, "triggered"),
        "identity_other_method": identity(4, "{}"),
        "identity_breakout_scope": identity(7, "country"),
        "identity_source_not_a_mapping": identity(3, "frame"),
        "identity_other_source": identity(3, {"artifacts": [], "study_id": "other"}),
        "identity_arm_roster_differs": identity(6, ["control", "treatment", "variant_b"]),
        "summary_of_another_fit": edited(
            lambda _, inference: (
                (
                    inference["fit_identity"].__setitem__(1, "basket"),
                    inference["evidence_identity"].__setitem__(1, "basket"),
                )
                and None
            )
        ),
        "without_scatter": edited(lambda fit, _: fit.pop("within_arm_scatter") and None),
        "scatter_emptied": state("within_arm_scatter", []),
        "denominator_support_wide": replay(
            edit_envelopes(
                rows,
                lambda body: (
                    body["evidence"]["fit_state"].update(
                        denominator_support=[
                            [arm, 0.5] for arm in body["evidence"]["fit_state"]["eligible_arms"]
                        ]
                    )
                    if body["metric"] == "revenue_per_order"
                    else None
                ),
                kind="fitted_multicovariate",
                first_only=False,
            ),
            metrics,
        ),
    }


@call(
    "directed.export_edges",
    "exports of fits with a null category, an unavailable projection, a withheld arm, an empty metric",
)
def directed_export_edges():
    base = units()
    indicator = CupedCovariate(name="country", kind="categorical", missing="impute-indicator")
    nulls = with_nulls(base, "country", 8, offset=2)
    three = units(
        360, 5, arms=(C, "variant_a", "variant_b"), effects={"variant_a": 0.4, "variant_b": 0.9}
    )

    def round_trip(frame: Any, metrics: Sequence[MetricSpec], **binding: Any) -> Any:
        def one():
            rows = exported(frame, list(metrics), **binding)
            bare = [
                MetricSpec(
                    name=m.name,
                    type=m.type,
                    numerator=m.numerator,
                    denominator=m.denominator,
                    missing=m.missing,
                )
                for m in metrics
            ]
            return {
                "formats": sorted({row["moments_format"] for row in rows}),
                "envelopes": envelopes(rows),
                "frame": summary(frame, list(metrics), **binding),
                "replay": replay(rows, bare),
            }

        return attempt(one)

    negate = {
        "orders": pl.when(pl.col("variant") == "variant_b")
        .then(-pl.col("orders"))
        .otherwise(pl.col("orders"))
    }
    negate_control = {
        "orders": pl.when(pl.col("variant") == C)
        .then(-pl.col("orders"))
        .otherwise(pl.col("orders"))
    }
    return {
        "null_category_fitted": round_trip(
            nulls, [mean_metric(decision_method=multi(indicator, PRE))]
        ),
        "null_category_cells": round_trip(nulls, [mean_metric(decision_method=multi(indicator))]),
        "negative_mean_fitted": round_trip(
            base.with_columns((pl.col("revenue") - 40.0).alias("revenue")),
            [mean_metric(decision_method=multi(PRE)), ratio_metric(decision_method=multi(PRE))],
        ),
        "ratio_arm_withheld": round_trip(
            three.with_columns(**negate),
            [ratio_metric(decision_method=multi(PRE), sensitivity_methods=(UNADJUSTED,))],
        ),
        "ratio_arm_withheld_cells": round_trip(
            three.with_columns(**negate), [ratio_metric(decision_method=multi(COUNTRY))]
        ),
        "ratio_control_withheld": round_trip(
            three.with_columns(**negate_control), [ratio_metric(decision_method=multi(PRE))]
        ),
        "outside_support_region": round_trip(
            small_design(9, 2),
            [mean_metric(decision_method=multi(*xs(2)), sensitivity_methods=(UNADJUSTED,))],
        ),
        "rank_deficient": round_trip(
            small_design(20, 2, seed=31).with_columns((2.0 * pl.col("x0") + 1.0).alias("x2")),
            [mean_metric(decision_method=multi(*xs(3)))],
        ),
        "covariate_constant_within_each_arm": round_trip(
            base.with_columns(
                pl.when(pl.col("variant") == C).then(4.0).otherwise(5.0).alias("pre_revenue")
            ),
            [mean_metric(decision_method=multi(PRE))],
        ),
        "covariate_constant": round_trip(
            base.with_columns(pl.lit(4.0).alias("pre_revenue")),
            [mean_metric(decision_method=multi(PRE, COUNTRY))],
        ),
        "covariate_near_overflow": round_trip(
            base.with_columns(
                pl.when(pl.int_range(pl.len()) % 2 == 0)
                .then(1.7e308)
                .otherwise(-1.7e308)
                .alias("pre_revenue")
            ),
            [mean_metric(decision_method=multi(PRE))],
        ),
        "covariate_arm_spread_overflows": round_trip(
            base.with_columns(
                pl.when(pl.int_range(pl.len()) % 4 == 0)
                .then(-1.7e308)
                .otherwise(1.7e308)
                .alias("pre_revenue")
            ),
            [mean_metric(decision_method=multi(PRE))],
        ),
        "only_a_metric_without_observed_rows": round_trip(
            base.with_columns(pl.lit(None, dtype=pl.Float64).alias("basket")),
            [MetricSpec(name="basket", missing="skip", decision_method=multi(PRE))],
        ),
        "declared_arm_without_units": round_trip(
            base,
            [ratio_metric(decision_method=multi(PRE))],
            design=Randomized(
                control_group=C,
                allocation={C: 0.4, T: 0.4, "variant_b": 0.2},
                allocation_scheme="independent",
            ),
        ),
        "covariate_subnormal": round_trip(
            base.with_columns((pl.col("pre_revenue") * 1e-322).alias("pre_revenue")),
            [mean_metric(decision_method=multi(PRE))],
        ),
        "scalar_covariate_missing_refused": round_trip(
            with_nulls(base, "pre_revenue", 9),
            [mean_metric(decision_method=CUPED, sensitivity_methods=(multi(COUNTRY),))],
        ),
        "metric_without_observed_rows": round_trip(
            base.with_columns(pl.lit(None, dtype=pl.Float64).alias("basket")),
            [
                mean_metric(decision_method=CUPED),
                MetricSpec(name="basket", missing="skip", decision_method=multi(PRE)),
            ],
        ),
        "scalar_metric_without_observed_rows": round_trip(
            base.with_columns(pl.lit(None, dtype=pl.Float64).alias("basket")),
            [
                mean_metric(
                    decision_method=CUPED,
                    sensitivity_methods=(
                        Method.cuped(covariates=PRE_ORDERS, name="orders_history"),
                    ),
                ),
                MetricSpec(
                    name="basket",
                    missing="skip",
                    decision_method=CUPED,
                    sensitivity_methods=(
                        Method.cuped(covariates=PRE_ORDERS, name="orders_history"),
                    ),
                ),
            ],
        ),
        "three_arms": round_trip(
            three,
            [
                mean_metric(
                    decision_method=CUPED,
                    sensitivity_methods=(
                        multi(PRE, COUNTRY, name="mixed"),
                        multi(COUNTRY, name="cells"),
                    ),
                )
            ],
        ),
        "encouragement_design": attempt(
            lambda: exported(
                base.with_columns((pl.int_range(pl.len()) % 2).alias("took")),
                [mean_metric(decision_method=CUPED)],
                design=Encouragement(
                    control_group=C,
                    uptake=UptakeSpec(fact="took"),
                    exclusion_restriction=ExclusionRestriction(justification="only through uptake"),
                ),
            )
        ),
        "sequential_plan": attempt(
            lambda: export_rows(
                *from_frame(
                    sequential_frame(),
                    **sequential_binding([mean_metric(decision_method=CUPED)], "revenue"),
                )
            )
        ),
    }


@call(
    "directed.imbalance_statistic_past_float_range",
    "a covariate difference of more standard errors than a float holds: flagged with a null statistic",
)
def directed_imbalance_statistic_past_float_range():
    def frame(treatment_value: float, spread: float) -> pl.DataFrame:
        rows = []
        for index in range(80):
            slot, treated = index // 2, index % 2 == 1
            rows.append(
                {
                    "user_id": f"u{index:03d}",
                    "variant": T if treated else C,
                    "revenue": (11.0 + slot % 3) if treated else (10.0 + (slot // 2) % 2),
                    "orders": 2.0 + (slot // 2) % 2,
                    "pre_revenue": treatment_value
                    if treated
                    else (spread if slot % 2 == 0 else -spread),
                }
            )
        return pl.DataFrame(rows)

    metrics = [mean_metric(decision_method=CUPED), ratio_metric(decision_method=CUPED)]
    return {
        "statistic_past_float_range": summary(frame(1e150, 1e-160), metrics),
        "statistic_large_but_finite": summary(frame(1e100, 1e-160), metrics),
        "covariate_square_past_float_range": summary(frame(1e300, 1e-160), metrics),
    }


@call(
    "directed.absorbed_factor_beside_a_categorical_covariate",
    "absorb_factor on per-level moments, and the mixed method with the same factor as a category",
)
def directed_absorbed_factor():
    from increment.estimators import absorb_factor

    def frame(levels: int, per_cell: int, spread: float, *, skewed: bool = False) -> pl.DataFrame:
        draw = random.Random(levels * 100 + per_cell)
        rows = []
        for level in range(levels):
            shift = spread * _NORMAL.inv_cdf(draw.random())
            for arm, effect in ((C, 0.0), (T, 0.6)):
                units_here = per_cell + (level % 3) * (2 if skewed and arm == T else 0)
                for unit in range(units_here):
                    value = 20.0 + shift + effect + _NORMAL.inv_cdf(draw.random())
                    rows.append((f"u{level}-{arm[0]}-{unit}", arm, f"s{level:02d}", value))
        return pl.DataFrame(
            rows, schema=["user_id", "variant", "store", "revenue"], orient="row"
        ).sort("user_id")

    def table(units_: pl.DataFrame) -> list[dict[str, Any]]:
        """One row of centered moments per store and arm."""
        out = []
        for (store, arm), part in sorted(
            units_.partition_by("store", "variant", as_dict=True).items()
        ):
            y = part["revenue"].to_list()
            ref = math.fsum(y) / len(y)
            out.append(
                {
                    "store": store,
                    "group_id": arm,
                    "n": len(y),
                    "ref_y": ref,
                    "cy1": math.fsum(v - ref for v in y),
                    "cy2": math.fsum((v - ref) ** 2 for v in y),
                }
            )
        return out

    store = CupedCovariate(name="store", kind="categorical")

    def beside(units_: pl.DataFrame) -> dict[str, Any]:
        return {
            "absorbed": {
                pooling: attempt(
                    lambda p=pooling: absorb_factor(
                        pl.DataFrame(table(units_)), factor="store", control=C, pooling=p
                    )
                )
                for pooling in ("partial", "hard", "none")
            },
            "covariate": summary(
                units_,
                [mean_metric(decision_method=multi(store), sensitivity_methods=(UNADJUSTED,))],
            ),
        }

    one_arm_level = frame(45, 8, 1.0).filter(
        ~((pl.col("store") == "s07") & (pl.col("variant") == T))
    )
    return {
        "45_stores_that_differ": beside(frame(45, 8, 2.0)),
        "45_stores_that_do_not_differ": beside(frame(45, 8, 0.0)),
        "12_stores": beside(frame(12, 20, 1.0)),
        "12_stores_with_unequal_shares": beside(frame(12, 20, 1.0, skewed=True)),
        "3_stores": beside(frame(3, 40, 1.0)),
        "2_stores": beside(frame(2, 40, 1.0)),
        "a_store_without_treatment_units": beside(one_arm_level),
    }


@call(
    "directed.mixed_plan_roles",
    "mixed CUPED under one-sided levels, margins and a selected secondary, and at a shorter level",
)
def directed_mixed_plan_roles():
    mixed = multi(PRE, COUNTRY, name="mixed")
    frame = units(480, 7, effects={T: 2.0})
    metrics = [
        MetricSpec(name="revenue", preferred_direction="increase", decision_method=mixed),
        MetricSpec(
            name="revenue_per_order",
            type="ratio",
            numerator="revenue",
            denominator="orders",
            preferred_direction="increase",
            decision_method=mixed,
        ),
        MetricSpec(
            name="converted",
            type="conversion",
            preferred_direction="increase",
            decision_method=mixed,
        ),
    ]

    def read_plan(**plan: Any) -> Any:
        return attempt(lambda: summary(frame, metrics, design=HALF, plan=AnalysisPlan(**plan)))

    guard = increment.ExperimentMetric
    corrected = increment.MultiplicitySpec(correction="bh", q=0.1)
    return {
        "one_sided": read_plan(primary="revenue", alternative="greater", alpha=0.1),
        "relative_margin": read_plan(
            primary="revenue_per_order", guardrails=(guard(metric="revenue", margin=0.05),)
        ),
        "absolute_margin": read_plan(
            primary="revenue_per_order", guardrails=(guard(metric="revenue", margin_abs=0.5),)
        ),
        "selected_secondary": read_plan(
            primary="converted",
            secondaries=("revenue", "revenue_per_order"),
            view_multiplicity=corrected,
        ),
        "selected_one_sided_secondary": read_plan(
            primary="converted",
            secondaries=("revenue", "revenue_per_order"),
            view_multiplicity=corrected,
            alternative="greater",
        ),
        "margin_beside_a_non_positive_mean": attempt(
            lambda: summary(
                frame.with_columns((pl.col("revenue") - 40.0).alias("revenue")),
                metrics[:1] + metrics[2:],
                design=HALF,
                plan=AnalysisPlan(
                    primary="converted", guardrails=(guard(metric="revenue", margin=0.05),)
                ),
            )
        ),
    }


@call(
    "directed.adjusted_means_that_cross_zero",
    "an adjusted denominator or numerator at or below zero whose raw mean is positive",
)
def directed_adjusted_means_that_cross_zero():
    def frame(column: str) -> pl.DataFrame:
        """A steep slope and a covariate gap carry the treatment's adjusted mean below zero."""
        rows = []
        for index in range(40):
            treated, slot = index % 2 == 1, index // 2
            x = float(slot % 5) + (8.0 if treated else 0.0)
            wave = float(slot % 4) * 0.5
            steep = 1.0 + 2.0 * float(slot % 5) + wave
            row = {"user_id": f"u{index:02d}", "variant": T if treated else C, "pre_revenue": x}
            row |= {"revenue": 20.0 + wave + 0.25 * slot, "orders": 9.0 + float(slot % 3)}
            rows.append({**row, column: steep})
        return pl.DataFrame(rows)

    below = frame("orders").with_columns(
        pl.when(pl.col("variant") == T).then(-pl.col("orders")).otherwise(pl.col("orders"))
    )
    both = {"decision_method": CUPED, "sensitivity_methods": (multi(PRE),)}
    return {
        "denominator": summary(frame("orders"), [ratio_metric(**both)]),
        "denominator_one_method": summary(
            frame("orders"), [ratio_metric(decision_method=multi(PRE))]
        ),
        "numerator": summary(frame("revenue"), [mean_metric(**both), ratio_metric(**both)]),
        "raw_denominator_negative": summary(below, [ratio_metric(**both)]),
    }


@call(
    "directed.ratio_screens",
    "a ratio near its covariance bound, and an imprecise denominator beside a negative numerator",
)
def directed_ratio_screens():
    base = units(60, 7)
    rows = []
    for index in range(80):  # each arm's denominators are 0.0625 plus or minus the same sizes
        slot, treated = index // 2, index % 2 == 1
        swing = (1.0 + (slot // 2) % 7) * (1.0 if slot % 2 == 0 else -1.0)
        rows.append(
            {
                "user_id": f"u{index:02d}",
                "variant": T if treated else C,
                "orders": 0.0625 + swing * (1.5 if treated else 1.0),
                "revenue": 10.0 + float(slot % 3) + swing,
                "pre_revenue": float(slot % 5) + 0.25 * swing,
            }
        )
    centred = pl.DataFrame(rows)

    def following(noise: float) -> pl.DataFrame:
        """Numerator and denominator are lines in the covariate, with means near zero."""
        draw, out = random.Random(11), []
        for arm in (C, T):
            xs = [_NORMAL.inv_cdf(draw.random()) for _ in range(40)]
            middle = math.fsum(xs) / len(xs)
            for slot, x in enumerate(xs):
                own = noise * _NORMAL.inv_cdf(draw.random())
                line = {"revenue": 5e-5 + 1.37 * (x - middle) + own}
                line |= {"orders": 6.5e-4 - 0.5 * (x - middle) + own, "pre_revenue": x - middle}
                out.append({"user_id": f"{arm[0]}{slot:02d}", "variant": arm, **line})
        return pl.DataFrame(out)

    metrics = [ratio_metric(decision_method=CUPED, sensitivity_methods=(UNADJUSTED,))]
    return {
        "proportional_near_zero_denominator": summary(
            centred.with_columns((3.0 * pl.col("orders")).alias("revenue")), metrics
        ),
        "proportional_plus_a_constant": summary(
            centred.with_columns((3.0 * pl.col("orders") + 1.0).alias("revenue")), metrics
        ),
        "both_follow_the_covariate": summary(following(0.0), metrics),
        "both_follow_the_covariate_nearly": summary(following(1e-13), metrics),
        "negative_numerator_imprecise_denominator": summary(
            centred.with_columns((pl.col("revenue") - 60.0).alias("revenue")), metrics
        ),
        "numerator_unit": {
            str(scale): summary(
                base.with_columns((pl.col("revenue") * scale).alias("revenue")),
                [ratio_metric(decision_method=multi(PRE, COUNTRY))],
            )
            for scale in (0.01, 1.0, 100.0)
        },
    }


@call(
    "directed.lift_past_float_range",
    "adjusted arm means so far apart that the lift, or only its upper bound, has no float",
)
def directed_lift_past_float_range():
    def far(high: float, low: float, *, wide: bool = False) -> pl.DataFrame:
        """Both arms hold the same covariate values, so the shared slope moves neither mean."""
        rows = []
        for index in range(80):
            slot, treated = index // 2, index % 2 == 1
            value = (9.0 if slot % 6 == 0 else 0.2) if wide else 20.0 + float(slot % 3)
            rows.append(
                {
                    "user_id": f"u{index:02d}",
                    "variant": T if treated else C,
                    "revenue": value * (high if treated else low),
                    "pre_revenue": float(slot % 5),
                }
            )
        return pl.DataFrame(rows)

    metrics = [mean_metric(decision_method=multi(PRE))]
    return {
        "lift": summary(far(1e152, 1e-157), metrics),
        "lift_scalar": summary(far(1e152, 1e-157), [mean_metric(decision_method=CUPED)]),
        "lift_unadjusted": summary(far(1e152, 1e-157), [mean_metric()]),
        "upper_bound": summary(far(8e151, 1e-156, wide=True), metrics),
    }


@call(
    "directed.constant_covariates_with_missing_values",
    "one observed value and gaps under each policy; every value missing; a category of one level",
)
def directed_constant_covariates_with_missing_values():
    base = units(120, 7)

    def one(value: float | None, policy: str) -> Any:
        frame = with_nulls(
            base.with_columns(pl.lit(value, dtype=pl.Float64).alias("pre_revenue")),
            "pre_revenue",
            5,
        )
        covariate = CupedCovariate(name="pre_revenue", kind="continuous", missing=policy)
        method = (
            multi(covariate, COUNTRY)
            if policy == "impute-indicator"
            else Method.cuped(covariates=covariate)
        )
        return summary(frame, [mean_metric(decision_method=method)])

    indicator = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute-indicator")
    single = CupedCovariate(name="country", kind="categorical", missing="impute-indicator")
    shifted_ = with_nulls(base.with_columns(pl.col("pre_revenue") + 1e3), "pre_revenue", 5)
    return {
        "zero:impute-indicator": one(0.0, "impute-indicator"),
        "four:impute-indicator": one(4.0, "impute-indicator"),
        "four:zero": one(4.0, "zero"),
        "four:impute": one(4.0, "impute"),
        "none:impute-indicator": one(None, "impute-indicator"),
        "none:zero": one(None, "zero"),
        "category_of_one_level": summary(
            with_nulls(base.with_columns(pl.lit("US").alias("country")), "country", 5),
            [mean_metric(decision_method=multi(single))],
        ),
        "far_from_zero": summary(shifted_, [mean_metric(decision_method=multi(indicator))]),
    }


@call(
    "directed.moments_with_wrong_roles",
    "arm moments whose covariate, denominator and cross moments do not belong together",
)
def directed_moments_with_wrong_roles():
    y, x, den = [1.0, 2.0, 4.0, 7.0], [1.0, 3.0, 2.0, 5.0], [2.0, 2.0, 3.0, 4.0]
    flat = [1.0, 1.0, 1.0, 1.0]
    return refusals(
        {
            "role_without_covariate": lambda: arm_stats(C, y, None, den, x_role="covariate"),
            "cross_without_denominator": lambda: arm_stats(C, y, x, None, cxden=1.0),
            "third_without_denominator": lambda: arm_stats(C, y, x, None, cden3=1.0),
            "cross_not_finite": lambda: arm_stats(C, y, x, den, cxden=float("inf")),
            "cross_with_a_constant_covariate": lambda: fit_cuped(
                [arm_stats(C, y, flat, cxy=1.0), arm_stats(T, y, x)]
            ),
            "cross_with_a_constant_outcome": lambda: fit_cuped(
                [arm_stats(C, flat, x, cxy=-1.0), arm_stats(T, y, x)]
            ),
            "cells_of_an_outcome_of_zeros": lambda: norm(
                fit_categorical_cells(
                    categorical_cells(
                        [0.0] * 24,
                        [C] * 12 + [T] * 12,
                        identity=("zeros",),
                        control=C,
                        arm_order=(C, T),
                        covariates={"k": ["a", "a", "b", "b"] * 6},
                    ),
                    control=C,
                )
            ),
        }
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
