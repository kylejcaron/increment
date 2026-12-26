"""Numeric snapshot of the public behaviour of priors and posteriors in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/bayes_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python bayes_old.py write <path.json>      record every call's public output
    python bayes_old.py compare <path>         recompute and print every difference; exit 1 if any
    python bayes_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: ``run(prior=...)`` and ``MetricSpec(prior=...)`` with ``Normal``, ``StudentTPrior``,
``MixturePrior`` and ``RelativeLiftPrior``; the posterior fields and probability accessors of
a result row; saved results read back; every public way data comes in.

Only modules and names without a leading underscore are imported: ``increment``,
``increment.estimators``, ``increment.workflows``, ``increment.tables``, ``increment.results``,
``increment.result_envelope``, ``increment.artifacts`` and the estimator modules
``increment.estimation.priors`` and ``increment.estimation.inference``.
Inputs are literal or seeded. Nothing touches the network; the warehouse is an in-memory
DuckDB database, and the only files are definitions and moments inside a temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import pickle
import random
import statistics
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import increment
import increment.artifacts as artifacts
from increment import (
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    Randomized,
    UptakeSpec,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    render,
    run,
)
from increment.estimation.inference import infer_lift, normal_posterior
from increment.estimation.priors import MixturePosterior, mixture_posterior, prior_from_payload
from increment.estimators import (
    IndependentBernoulliOrder,
    MixturePrior,
    Normal,
    RelativeLiftPrior,
    StudentTPrior,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.result_envelope import AnalysisEnvelope, ResultCell
from increment.results import LiftEstimate
from increment.tables import estimates_to_readout
from increment.workflows import export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
HALF = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")


# --------------------------------------------------------------------------------------
# The six prior declarations of the reference page, and the one of the guide.
# --------------------------------------------------------------------------------------

LOG_NORMAL = Normal(mu=0.0, sigma=0.05)
LOG_T = StudentTPrior(nu=4, scale=0.10)
LOG_MIX = MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(0.02, 0.20))
REL_NORMAL = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))
REL_T = RelativeLiftPrior(distribution=StudentTPrior(nu=4, scale=0.10))
REL_MIX = RelativeLiftPrior(
    distribution=MixturePrior(weights=(0.25, 0.75), means=(-0.10, 0.20), sigmas=(0.05, 0.10))
)
PRIORS: dict[str, Any] = {
    "log_normal": LOG_NORMAL,
    "log_student_t": LOG_T,
    "log_mixture": LOG_MIX,
    "relative_normal": REL_NORMAL,
    "relative_student_t": REL_T,
    "relative_mixture": REL_MIX,
}


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads from rows that may carry a posterior.
# --------------------------------------------------------------------------------------

# Accessors without arguments, then the two with a threshold.
ROW_READS = (
    "chance_to_beat",
    "chance_to_beat_favorable",
    "prob_favorable",
    "risk_if_shipped",
    "risk_if_shipped_favorable",
    "p_value",
    "stat_sig",
)
BEYOND = (0.0, 0.05, -0.05)
WITHIN = (0.05, 0.5)


def reads(row: Any, *, beyond: Sequence[float] = BEYOND, within: Sequence[float] = WITHIN) -> Any:
    """Every posterior accessor of one row, and the two sampling verdicts beside them."""
    out: dict[str, Any] = {
        name: attempt(getattr(row, name)) for name in ROW_READS if hasattr(row, name)
    }
    if hasattr(row, "prob_beyond"):
        out["prob_beyond"] = {
            repr(value): attempt(lambda v=value: row.prob_beyond(v)) for value in beyond
        }
    if hasattr(row, "prob_within"):
        out["prob_within"] = {
            repr(value): attempt(lambda v=value: row.prob_within(v)) for value in within
        }
    return out


def posterior_columns(rows: Any) -> Any:
    """The posterior and prior columns ``tables.estimates_to_readout`` projects for each row."""
    return [
        {key: value for key, value in row.items() if key.startswith(("posterior", "prior"))}
        for row in estimates_to_readout(rows)
    ]


def describe(
    rows: Any, backend: str | None = "polars", *, drop: Sequence[str] = (), **thresholds: Any
) -> dict[str, Any]:
    """One collection of result rows as a user reads it: frame, accessors, table columns.

    ``drop`` names frame columns that are left out of the record.
    """
    out: dict[str, Any] = {"collection": type(rows).__name__}
    if backend is not None:
        frame = attempt(lambda: rows.to_frame(backend=backend))
        if drop and "$rows" in frame:
            frame["$columns"] = [name for name in frame["$columns"] if name not in drop]
            frame["$rows"] = [
                {name: value for name, value in row.items() if name not in drop}
                for row in frame["$rows"]
            ]
        out["frame"] = frame
    out["reads"] = attempt(lambda: [reads(row, **thresholds) for row in rows])
    out["table"] = attempt(lambda: posterior_columns(rows))
    return out


def posterior_metadata(result: Any) -> Any:
    """The posterior record the run's metadata keeps for each cell."""
    return [
        {
            "metric": cell.cell.metric,
            "group_id": cell.cell.group_id,
            "method": cell.cell.method,
            "estimand": cell.cell.estimand,
            "value_scale": cell.cell.value_scale,
            "dimension_value": cell.cell.dimension_value,
            "ds": cell.cell.ds,
            "posterior": cell.posterior,
        }
        for cell in result.metadata.cells
    ]


def posterior_lines(result: Any, audience: str = "full") -> list[str]:
    """The lines of ``render`` that speak of a posterior; the rest belongs to other units."""
    return [line for line in render(result, audience).splitlines() if "posterior" in line]


def read(
    experiment: Any,
    reader: Any,
    *,
    view: Any = None,
    backend: str | None = "polars",
    run_options: Mapping[str, Any] | None = None,
    full: bool = False,
    lines: bool = False,
    then: Callable[[Any, Any, Any], Any] | None = None,
    drop: Sequence[str] = (),
    **thresholds: Any,
) -> dict[str, Any]:
    """Run the experiment and record the rows, their accessors and the posterior metadata.

    ``view`` declares and selects one view; ``full`` adds effects, decisions, metadata and
    cells; ``lines`` adds the rendered posterior lines; ``then(experiment, reader, result)``
    adds whatever else the call reads afterwards; ``drop`` names frame columns left out.
    """
    out: dict[str, Any] = {}
    try:
        options = dict(run_options or {})
        if view is not None:
            experiment = experiment.with_views(view)
            options.setdefault("views", (view,))
        result = run(experiment, reader, **options)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    try:
        rows = result.readout() if view is None else result.readout(view)
    except Exception as error:
        out["readout"] = {"$raised": raised(error)}
    else:
        out["readout"] = describe(rows, backend, drop=drop, **thresholds)
    out["effects"] = attempt(lambda: result.effects)
    out["posterior"] = attempt(lambda: posterior_metadata(result))
    if full:
        out["decisions"] = attempt(lambda: result.decisions)
        out["metadata"] = attempt(lambda: result.metadata)
        out["cells"] = attempt(lambda: result.cells)
        out["result_frame"] = attempt(lambda: result.to_frame(backend=backend or "polars"))
    if lines:
        out["lines"] = attempt(lambda: posterior_lines(result))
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


def summary(
    frame: Any,
    metrics: Any,
    prior: Any = "unset",
    *,
    reading: Mapping[str, Any] | None = None,
    **more: Any,
) -> Any:
    """The usual unit-summary binding of this script's frames, run with ``prior``."""
    binding = {"shape": "summary", "unit": "user_id", "group": "variant", "control": C}
    binding.update(more)
    if "design" in binding:
        binding.pop("control")
    reading = dict(reading or {})
    if not (isinstance(prior, str) and prior == "unset"):
        reading["run_options"] = {**reading.get("run_options", {}), "prior": prior}
    return analyze(frame, reading=reading, metrics=metrics, **binding)


def each_prior(function: Callable[[Any], Any], priors: Mapping[str, Any] = PRIORS) -> Any:
    """One sub-result per prior declaration."""
    return {name: function(prior) for name, prior in priors.items()}


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit rows. ``random.Random.random`` and ``NormalDist.inv_cdf`` are
# fixed algorithms, so the rows do not depend on the numpy version.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()
COUNTRIES = ("US", "CA", "GB")


def unit_columns(
    n: int = 400,
    seed: int = 11,
    *,
    arms: Sequence[str] = (C, T),
    lifts: Mapping[str, float] | None = None,
    rates: Mapping[str, float] | None = None,
) -> dict[str, list[Any]]:
    """One row per unit: a positive outcome, a ratio denominator, a conversion, a latency,
    a pre-period covariate, a segment, a randomization cluster and an exposure day.

    ``lifts`` multiplies an arm's ``revenue`` and ``latency``; ``rates`` sets an arm's
    conversion rate. ``store`` is nested in the arm, so it is a valid cluster column.
    """
    rng = random.Random(seed)
    lifts = {T: 0.06} if lifts is None else lifts
    rates = {C: 0.30, T: 0.36} if rates is None else rates
    names = (
        "user_id",
        "variant",
        "revenue",
        "orders",
        "converted",
        "latency",
        "pre_revenue",
        "country",
        "store",
        "day",
    )
    out: dict[str, list[Any]] = {name: [] for name in names}

    def z() -> float:
        return _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))

    for index in range(n):
        arm = arms[min(int(rng.random() * len(arms)), len(arms) - 1)]
        pre = math.exp(3.0 + 0.4 * z())
        factor = 1.0 + lifts.get(arm, 0.0)
        revenue = (0.5 * pre + 10.0 * math.exp(0.3 * z())) * factor
        orders = 1 + int(rng.random() * 4)
        converted = int(rng.random() < rates.get(arm, 0.30))
        latency = 100.0 * math.exp(0.5 * z()) * factor
        country = COUNTRIES[int(rng.random() * 3)]
        values = (
            f"u{index:05d}",
            arm,
            revenue,
            float(orders),
            converted,
            latency,
            pre,
            country,
            f"{arm[0]}{index % 12:02d}",
            1 + index % 3,
        )
        for name, value in zip(names, values, strict=True):
            out[name].append(value)
    return out


def units(n: int = 400, seed: int = 11, **options: Any) -> pl.DataFrame:
    return pl.DataFrame(unit_columns(n, seed, **options))


def mean_metric(name: str = "revenue", **more: Any) -> MetricSpec:
    return MetricSpec(name=name, type="mean", **more)


def ratio_metric(**more: Any) -> MetricSpec:
    return MetricSpec(
        name="revenue_per_order", type="ratio", numerator="revenue", denominator="orders", **more
    )


def conversion_metric(**more: Any) -> MetricSpec:
    return MetricSpec(name="converted", type="conversion", **more)


def quantile_metric(**more: Any) -> MetricSpec:
    return MetricSpec(
        name="p90_latency", type="quantile", value_column="latency", quantile=0.9, **more
    )


def four_kinds() -> list[MetricSpec]:
    """A mean that should rise, a ratio that should fall, a neutral rate, an undeclared p90."""
    return [
        mean_metric(preferred_direction="increase"),
        ratio_metric(preferred_direction="decrease"),
        conversion_metric(preferred_direction="neutral"),
        quantile_metric(),
    ]


REVENUE_UP = mean_metric(preferred_direction="increase")


# --------------------------------------------------------------------------------------
# guide.*: the examples of docs/guides/priors-and-decisions.md and
# docs/reference/bayesian-results.md, as written there.
# --------------------------------------------------------------------------------------


def guide_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(40)],
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "revenue": [8.0, 12.0] * 10 + [10.0, 14.0] * 10,
        }
    )


@call("guide.run_and_read", "guide: a skeptical relative Normal prior on a 20% lift, read back")
def guide_run_and_read():
    experiment, reader = from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
    )
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))

    def printed(_experiment: Any, _reader: Any, result: Any) -> Any:
        row = next(iter(result.readout()))
        return {
            "sampling_lift": row.require_lift().value,
            "posterior_available": row.posterior_available,
            "posterior_median": row.posterior_estimate,
            "posterior_interval": [row.posterior_lb, row.posterior_ub],
            "probability_of_an_increase": row.chance_to_beat(),
            "reason": [row.posterior_reason_code, row.posterior_reason_context],
        }

    return read(
        experiment, reader, run_options={"prior": prior}, full=True, lines=True, then=printed
    )


@call("guide.next_effect_prior", "guide and reference: the predictive prior and its table")
def guide_next_effect_prior():
    prior = RelativeLiftPrior(distribution=Normal(mu=0.02, sigma=math.hypot(0.01, 0.10)))
    targets = {
        "pooled_mean": Normal(mu=0.02, sigma=0.01),
        "next_true_effect": prior.distribution,
        "future_noisy_estimate": Normal(mu=0.02, sigma=math.hypot(0.01, 0.10, 0.05)),
    }
    return {
        "prior": attempt(lambda: prior),
        "table": {
            name: {
                "sd": target.sigma,
                "interval": attempt(lambda t=target: [t.quantile(0.025), t.isf(0.025)]),
                "above_10_percent": attempt(lambda t=target: t.survival(0.10)),
            }
            for name, target in targets.items()
        },
    }


@call("guide.reference_declarations", "reference: the wrapped and unwrapped declarations")
def guide_reference_declarations():
    declarations = {
        "relative_normal": lambda: RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10)),
        "relative_heavy_tail": lambda: RelativeLiftPrior(
            distribution=StudentTPrior(nu=4, scale=0.10)
        ),
        "relative_mixture": lambda: RelativeLiftPrior(
            distribution=MixturePrior(
                weights=(0.25, 0.75), means=(-0.10, 0.20), sigmas=(0.05, 0.10)
            )
        ),
        "log_normal": lambda: Normal(mu=0.0, sigma=0.05),
        "log_heavy_tail": lambda: StudentTPrior(nu=4, scale=0.10),
        "log_mixture": lambda: MixturePrior(
            weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(0.02, 0.20)
        ),
        "student_t_sd_10_percent": lambda: RelativeLiftPrior(
            distribution=StudentTPrior(nu=4, scale=0.10 * math.sqrt((4 - 2) / 4))
        ),
    }
    return {
        name: {
            "model": attempt(build),
            "python": attempt(lambda b=build: b().model_dump()),
            "json": attempt(lambda b=build: b().model_dump_json()),
        }
        for name, build in declarations.items()
    }


@call("guide.reference_yaml_binding", "reference: the tagged per-metric prior of a definition")
def guide_reference_yaml_binding():
    bindings = {
        "student_t": {
            "metric": "revenue",
            "prior": {
                "type": "relative_lift",
                "distribution": {"type": "student_t", "nu": 4, "scale": 0.10, "k": 80},
            },
        },
        "normal": {
            "metric": "revenue",
            "prior": {
                "type": "relative_lift",
                "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.10},
            },
        },
        "normal_mixture": {
            "metric": "revenue",
            "prior": {
                "type": "relative_lift",
                "distribution": {
                    "type": "normal_mixture",
                    "weights": [0.25, 0.75],
                    "means": [-0.10, 0.20],
                    "sigmas": [0.05, 0.10],
                },
            },
        },
        "unwrapped_normal": {"metric": "revenue", "prior": {"mu": 0.0, "sigma": 0.05}},
    }
    return {
        name: {
            "binding": attempt(lambda p=payload: ExperimentMetric.model_validate(p)),
            "json": attempt(
                lambda p=payload: ExperimentMetric.model_validate(p).model_dump(mode="json")
            ),
            "metric_spec": attempt(
                lambda p=payload: MetricSpec(name="revenue", type="mean", prior=p["prior"]).prior
            ),
        }
        for name, payload in bindings.items()
    }


@call("guide.reference_worked_update", "reference: x=0.20, s_r=0.10, relative Normal(0, 0.10)")
def guide_reference_worked_update():
    # s_r = (1 + x) * s_log, split evenly between the two arms.
    arm_se = 0.10 / 1.20 / math.sqrt(2.0)
    row = infer_lift(
        "revenue",
        T,
        "unadjusted",
        math.log(1.20),
        arm_se,
        arm_se,
        prior=RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10)),
        method_role="decision",
    )
    return {"row": attempt(lambda: row), "reads": reads(row), "sd": math.sqrt(0.005)}


@call("guide.reference_arithmetic_means", "reference: [4, 16] against [1, 29] is +50% anyway")
def guide_reference_arithmetic_means():
    frame = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(80)],
            "variant": [C] * 40 + [T] * 40,
            "revenue": [4.0, 16.0] * 20 + [1.0, 29.0] * 20,
        }
    )
    return {
        "no_prior": summary(frame, [mean_metric()]),
        "relative_normal": summary(frame, [mean_metric()], REL_NORMAL),
        "log_normal": summary(frame, [mean_metric()], LOG_NORMAL),
    }


# --------------------------------------------------------------------------------------
# family.*: each declaration on each metric kind of a unit summary.
# --------------------------------------------------------------------------------------


def _family(name: str) -> None:
    @call(f"family.{name}", f"{name} prior on a mean, a ratio, a conversion and a quantile")
    def _run():
        return summary(units(), four_kinds(), PRIORS[name], reading={"lines": True})


for _name in PRIORS:
    _family(_name)


@call("family.no_prior", "the same four metrics with the prior omitted, and with prior=None")
def family_no_prior():
    return {
        "omitted": summary(units(), four_kinds()),
        "none": summary(units(), four_kinds(), None),
    }


@call("family.three_arms", "each declaration on a mean with two treatment arms")
def family_three_arms():
    frame = units(600, 13, arms=(C, "a", "b"), lifts={"a": 0.04, "b": -0.03})
    return each_prior(lambda prior: summary(frame, [REVENUE_UP], prior))


# --------------------------------------------------------------------------------------
# law.*: the public distribution objects and update functions, called directly.
# --------------------------------------------------------------------------------------


def law(log_rr: float, se: float, prior: Any, *, row: bool = True, **options: Any) -> Any:
    """``infer_lift`` on a joint log ratio whose SE is split evenly between the arms."""
    reading = {key: options.pop(key) for key in ("beyond", "within") if key in options}
    arm = se / math.sqrt(2.0)
    try:
        estimate = infer_lift(
            "revenue",
            T,
            "unadjusted",
            log_rr,
            arm,
            arm,
            prior=prior,
            method_role="decision",
            **options,
        )
    except Exception as error:
        return {"$raised": raised(error)}
    out: dict[str, Any] = {"reads": reads(estimate, **reading)}
    if row:
        out["row"] = attempt(lambda: estimate)
    return out


TYPICAL = (math.log(1.2), 0.05)


def distribution(target: Any) -> dict[str, Any]:
    """Every operation the decision statistics use, on one distribution object."""
    return {
        "cdf": {repr(x): attempt(lambda x=x: target.cdf(x)) for x in (-1.0, 0.0, 0.03, 1.0)},
        "survival": {
            repr(x): attempt(lambda x=x: target.survival(x)) for x in (-1.0, 0.0, 0.03, 1.0)
        },
        "quantile": {
            repr(p): attempt(lambda p=p: target.quantile(p))
            for p in (0.0, 1e-300, 1e-12, 0.025, 0.5, 0.975, 1.0)
        },
        "isf": {
            repr(p): attempt(lambda p=p: target.isf(p))
            for p in (0.0, 1e-300, 1e-12, 0.025, 0.5, 0.975, 1.0)
        },
        "between": {
            f"{lower!r}..{upper!r}": attempt(
                lambda lower=lower, upper=upper: target.probability_between(lower, upper)
            )
            for lower, upper in ((-0.05, 0.05), (0.5, 0.6), (-0.6, -0.5), (9.0, 9.5), (0.1, 0.1))
        },
        "negative_part": {
            scale: attempt(lambda s=scale: target.expected_negative_part(scale=s))
            for scale in ("linear", "log", "percent")
        },
        "positive_part": {
            scale: attempt(lambda s=scale: target.expected_positive_part(scale=s))
            for scale in ("linear", "log", "percent")
        },
    }


@call("law.normal_distribution", "Normal: tails, quantiles, interval mass and partial means")
def law_normal_distribution():
    targets = {
        "centered": Normal(mu=0.0, sigma=0.05),
        "positive": Normal(mu=0.04, sigma=0.02),
        "negative": Normal(mu=-0.3, sigma=0.1),
        "far_positive": Normal(mu=5.0, sigma=0.1),
        "far_negative": Normal(mu=-40.0, sigma=0.5),
        "huge_sigma": Normal(mu=0.0, sigma=1e200),
        "tiny_sigma": Normal(mu=1e-12, sigma=1e-300),
    }
    out = {name: distribution(target) for name, target in targets.items()}
    out["precision"] = {name: attempt(lambda t=t: t.precision) for name, t in targets.items()}
    return out


@call("law.normal_posterior", "normal_posterior: the precision-weighted update and its edges")
def law_normal_posterior():
    cases = {
        "default_flat": (0.18, 0.05, None),
        "skeptical": (0.18, 0.05, Normal(mu=0.0, sigma=0.05)),
        "prior_tighter": (0.18, 0.05, Normal(mu=0.0, sigma=0.01)),
        "prior_wider": (0.18, 0.05, Normal(mu=0.1, sigma=0.5)),
        "opposite_signs": (0.18, 0.05, Normal(mu=-0.2, sigma=0.05)),
        "negative_both": (-0.18, 0.05, Normal(mu=-0.2, sigma=0.05)),
        "equal_sigma": (0.18, 0.05, Normal(mu=0.02, sigma=0.05)),
        "large_offset": (1e9 + 0.25, 0.05, Normal(mu=1e9, sigma=0.05)),
        "ratio_underflows": (0.18, 1e-200, Normal(mu=0.0, sigma=1e200)),
        "ratio_underflows_prior": (0.18, 1e200, Normal(mu=0.02, sigma=1e-200)),
        "near_overflow": (1e300, 1e290, Normal(mu=-1e300, sigma=1e295)),
        "zero_se": (0.18, 0.0, Normal(mu=0.0, sigma=0.05)),
        "negative_se": (0.18, -0.05, None),
        "nan_estimate": (math.nan, 0.05, None),
    }
    return {name: attempt(lambda a=args: normal_posterior(*a)) for name, args in cases.items()}


@call("law.student_t_components", "StudentTPrior.components: the k-node expansion")
def law_student_t_components():
    declarations = {
        "nu4_k80": StudentTPrior(nu=4, scale=0.10),
        "nu4_k2": StudentTPrior(nu=4, scale=0.10, k=2),
        "nu4_k3": StudentTPrior(nu=4, scale=0.10, k=3),
        "nu1_k5": StudentTPrior(nu=1, scale=0.02, k=5),
        "nu200_k4": StudentTPrior(nu=200, scale=0.10, k=4),
        "nu_half_k4": StudentTPrior(nu=0.5, scale=1.0, k=4),
    }
    out = {name: attempt(lambda p=prior: p.components()) for name, prior in declarations.items()}
    out["k80_weight_sum"] = attempt(
        lambda: math.fsum(StudentTPrior(nu=4, scale=0.10).components().weights)
    )
    out["mixture_is_itself"] = attempt(lambda: LOG_MIX.components() is LOG_MIX)
    return out


def _posterior_mixture(estimate: float, se: float, prior: MixturePrior) -> Any:
    try:
        posterior = mixture_posterior(estimate, se, prior)
    except Exception as error:
        return {"$raised": raised(error)}
    return {"posterior": norm(posterior), "operations": distribution(posterior)}


@call("law.mixture_posterior", "mixture_posterior and MixturePosterior: update and queries")
def law_mixture_posterior():
    spike_slab = MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(0.02, 0.20))
    shifted = MixturePrior(weights=(0.25, 0.75), means=(-0.10, 0.20), sigmas=(0.05, 0.10))
    cases = {
        "spike_slab": (0.18, 0.05, spike_slab),
        "shifted": (0.18, 0.05, shifted),
        "single_component": (
            0.18,
            0.05,
            MixturePrior(weights=(1.0,), means=(0.0,), sigmas=(0.05,)),
        ),
        "student_t_expansion": (0.18, 0.05, StudentTPrior(nu=4, scale=0.10).components()),
        "many_sigma_surprise": (40.0, 0.01, spike_slab),
        "negative_estimate": (-0.18, 0.05, shifted),
        "prior_tighter_than_se": (0.18, 0.5, spike_slab),
        "weight_underflows": (
            0.0,
            1e-3,
            MixturePrior(weights=(0.5, 0.5), means=(0.0, 300.0), sigmas=(1e-3, 1e-3)),
        ),
        "penalty_overflows": (
            1e200,
            1e-200,
            MixturePrior(weights=(0.5, 0.5), means=(0.0, 1e200), sigmas=(1e-200, 1e-200)),
        ),
        "zero_se": (0.18, 0.0, spike_slab),
        "negative_se": (0.18, -0.05, spike_slab),
    }
    out = {name: _posterior_mixture(*args) for name, args in cases.items()}
    wide = MixturePosterior(
        weights=np.array([0.5, 0.5]), means=np.array([0.0, 0.0]), sigmas=np.array([1e-3, 1.0])
    )
    out["tail_wider_than_bracket"] = {
        "quantile": {repr(p): attempt(lambda p=p: wide.quantile(p)) for p in (1e-40, 1.0 - 1e-16)},
        "isf": {repr(p): attempt(lambda p=p: wide.isf(p)) for p in (1e-40, 1.0 - 1e-16)},
    }
    zero_weight = MixturePosterior(
        weights=np.array([0.0, 1.0]), means=np.array([5.0, 0.1]), sigmas=np.array([0.1, 0.05])
    )
    out["zero_weight_component"] = distribution(zero_weight)
    return out


@call("law.payloads", "prior_from_payload: every tag, untagged legacy shapes and refusals")
def law_payloads():
    payloads: dict[str, Any] = {
        "normal_untagged": {"mu": 0.0, "sigma": 0.05},
        "student_t_untagged": {"nu": 4, "scale": 0.1},
        "student_t_untagged_k": {"nu": 4, "scale": 0.1, "k": 12},
        "mixture_untagged": {"weights": [0.5, 0.5], "means": [0.0, 0.0], "sigmas": [0.02, 0.2]},
        "relative_normal": {
            "type": "relative_lift",
            "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
        },
        "relative_student_t": {
            "type": "relative_lift",
            "distribution": {"type": "student_t", "nu": 4, "scale": 0.1, "k": 80},
        },
        "relative_mixture": {
            "type": "relative_lift",
            "distribution": {
                "type": "normal_mixture",
                "weights": [0.25, 0.75],
                "means": [-0.1, 0.2],
                "sigmas": [0.05, 0.1],
            },
        },
        "instance_normal": LOG_NORMAL,
        "instance_relative": REL_T,
        "tag_normal": {"type": "normal", "mu": 0.0, "sigma": 0.05},
        "tag_student_t": {"type": "student_t", "nu": 4, "scale": 0.1},
        "tag_unknown": {"type": "cauchy", "scale": 0.1},
        "tag_not_text": {"type": 3, "mu": 0.0, "sigma": 0.05},
        "distribution_without_type": {"distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1}},
        "relative_untagged_distribution": {
            "type": "relative_lift",
            "distribution": {"mu": 0.0, "sigma": 0.1},
        },
        "relative_unknown_distribution": {
            "type": "relative_lift",
            "distribution": {"type": "cauchy", "scale": 0.1},
        },
        "relative_distribution_not_mapping": {"type": "relative_lift", "distribution": 0.1},
        "relative_extra_field": {
            "type": "relative_lift",
            "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
            "truncate": True,
        },
        "relative_normal_extra_field": {
            "type": "relative_lift",
            "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1, "nu": 4},
        },
        "relative_nu_above_200": {
            "type": "relative_lift",
            "distribution": {"type": "student_t", "nu": 201, "scale": 0.1},
        },
        "relative_sigma_zero": {
            "type": "relative_lift",
            "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.0},
        },
        "relative_weights_off": {
            "type": "relative_lift",
            "distribution": {
                "type": "normal_mixture",
                "weights": [0.5, 0.6],
                "means": [0.0, 0.0],
                "sigmas": [0.1, 0.1],
            },
        },
        "empty": {},
        "none": None,
        "text": "normal",
        "number": 0.1,
        "normal_missing_sigma": {"mu": 0.0},
        "normal_sigma_zero": {"mu": 0.0, "sigma": 0.0},
        "student_t_nu_above_200": {"nu": 200.5, "scale": 0.1},
    }
    return {
        name: attempt(lambda p=payload: prior_from_payload(p)) for name, payload in payloads.items()
    }


# --------------------------------------------------------------------------------------
# option.*: every documented parameter of a declaration, and the run settings that move a
# posterior summary. Numeric options: default, typical, both ends, just outside each end.
# --------------------------------------------------------------------------------------


def summaries(row: Any) -> Any:
    """The posterior summary fields of a row, without the rest of it."""
    return {
        name: getattr(row, name)
        for name in type(row).model_fields
        if name.startswith("posterior") or name in ("prior_spec", "null_lift", "null_abs")
    }


def brief(log_rr: float, se: float, prior: Any, **options: Any) -> Any:
    """The posterior summary and accessors of one ``infer_lift`` row."""
    reading = {key: options.pop(key) for key in ("beyond", "within") if key in options}
    arm = se / math.sqrt(2.0)
    try:
        row = infer_lift(
            "revenue",
            T,
            "unadjusted",
            log_rr,
            arm,
            arm,
            prior=prior,
            method_role="decision",
            **options,
        )
    except Exception as error:
        return {"$raised": raised(error)}
    return {"summary": attempt(lambda: summaries(row)), "reads": reads(row, **reading)}


def declare_brief(build: Callable[[], Any], **options: Any) -> Any:
    """Build a declaration and, when it is accepted, update it at a typical likelihood."""
    try:
        prior = build()
    except Exception as error:
        return {"declare": {"$raised": raised(error)}}
    return {"declare": norm(prior), "update": brief(*TYPICAL, prior, **options)}


def brief_scales(build: Callable[[], Any]) -> dict[str, Any]:
    """One distribution unwrapped (log lift) and inside ``RelativeLiftPrior``."""
    return {
        "log": declare_brief(build),
        "relative": declare_brief(lambda: RelativeLiftPrior(distribution=build())),
    }


@call("option.normal_mu_sigma", "Normal(mu, sigma): typical, both ends, just outside each")
def option_normal_mu_sigma():
    sigmas = {
        "typical": 0.10,
        "smallest_float": math.nextafter(0.0, 1.0),
        "tiny": 1e-12,
        "flat_default": 1e6,
        "largest_float": sys.float_info.max,
        "zero": 0.0,
        "negative": -0.10,
        "infinite": math.inf,
        "nan": math.nan,
        "text": "0.1",
        "none": None,
    }
    mus = {
        "typical_positive": 0.02,
        "typical_negative": -0.05,
        "below_total_loss": -2.0,
        "large": 1e6,
        "largest_float": sys.float_info.max,
        "infinite": math.inf,
        "nan": math.nan,
    }
    return {
        "sigma": {
            name: brief_scales(lambda s=sigma: Normal(mu=0.0, sigma=s))
            for name, sigma in sigmas.items()
        },
        "mu": {
            name: brief_scales(lambda m=mu: Normal(mu=m, sigma=0.10)) for name, mu in mus.items()
        },
        "missing_sigma": attempt(lambda: Normal(mu=0.0)),
        "missing_mu": attempt(lambda: Normal(sigma=0.1)),
        "frozen": attempt(lambda: setattr(Normal(mu=0.0, sigma=0.1), "sigma", 0.2)),
    }


@call("option.student_t_nu", "StudentTPrior.nu: typical, the ends 0 and 200, just outside")
def option_student_t_nu():
    values = {
        "typical_4": 4,
        "one": 1,
        "two": 2,
        "fractional": 2.5,
        "just_above_zero": 1e-3,
        "thirty": 30,
        "upper_end_200": 200,
        "just_above_200": math.nextafter(200.0, math.inf),
        "zero": 0,
        "negative": -4,
        "infinite": math.inf,
        "nan": math.nan,
    }
    return {
        name: brief_scales(lambda nu=nu: StudentTPrior(nu=nu, scale=0.10))
        for name, nu in values.items()
    }


@call("option.student_t_scale", "StudentTPrior.scale: typical, both ends, just outside")
def option_student_t_scale():
    values = {
        "typical": 0.10,
        "sd_10_percent": 0.10 * math.sqrt((4 - 2) / 4),
        "small": 1e-6,
        "large": 1e6,
        "zero": 0.0,
        "negative": -0.10,
        "infinite": math.inf,
        "nan": math.nan,
    }
    return {
        name: brief_scales(lambda scale=scale: StudentTPrior(nu=4, scale=scale))
        for name, scale in values.items()
    }


@call(
    "option.student_t_k", "StudentTPrior.k: default 80, lower end 2, outside; relative ignores it"
)
def option_student_t_k():
    values = {
        "default": None,
        "lower_end_2": 2,
        "three": 3,
        "twenty": 20,
        "two_hundred": 200,
        "one": 1,
        "zero": 0,
        "fractional": 2.5,
        "text": "many",
    }

    def build(k: Any) -> Any:
        return (
            StudentTPrior(nu=4, scale=0.10) if k is None else StudentTPrior(nu=4, scale=0.10, k=k)
        )

    return {name: brief_scales(lambda k=k: build(k)) for name, k in values.items()}


@call("option.mixture_components", "MixturePrior: weights within 1e-9 of one, shapes, signs")
def option_mixture_components():
    def mixture(weights: Any, means: Any = (0.0, 0.1), sigmas: Any = (0.02, 0.20)) -> Any:
        return lambda: MixturePrior(weights=weights, means=means, sigmas=sigmas)

    cases = {
        "typical": mixture((0.5, 0.5)),
        "sum_just_inside_above": mixture((0.5, 0.5 + 5e-10)),
        "sum_just_inside_below": mixture((0.5, 0.5 - 5e-10)),
        "sum_just_outside_above": mixture((0.5, 0.5 + 2e-9)),
        "sum_just_outside_below": mixture((0.5, 0.5 - 2e-9)),
        "sum_far": mixture((0.5, 0.6)),
        "one_component": mixture((1.0,), (0.0,), (0.05,)),
        "three_components": mixture((0.2, 0.3, 0.5), (-0.1, 0.0, 0.2), (0.05, 0.02, 0.1)),
        "identical_components": mixture((0.5, 0.5), (0.0, 0.0), (0.05, 0.05)),
        "tiny_weight": mixture((1e-300, 1.0 - 1e-300)),
        "zero_weight": mixture((0.0, 1.0)),
        "negative_weight": mixture((-0.5, 1.5)),
        "zero_sigma": mixture((0.5, 0.5), (0.0, 0.1), (0.0, 0.2)),
        "negative_sigma": mixture((0.5, 0.5), (0.0, 0.1), (-0.02, 0.2)),
        "nan_mean": mixture((0.5, 0.5), (math.nan, 0.1)),
        "infinite_sigma": mixture((0.5, 0.5), (0.0, 0.1), (0.02, math.inf)),
        "empty": mixture((), (), ()),
        "lengths_differ": mixture((0.5, 0.5), (0.0,), (0.02, 0.2)),
        "lists": mixture([0.5, 0.5], [0.0, 0.1], [0.02, 0.2]),
    }
    return {name: brief_scales(build) for name, build in cases.items()}


@call("option.relative_wrapper", "RelativeLiftPrior: its type tag and what it wraps")
def option_relative_wrapper():
    cases = {
        "default_type": lambda: RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1)),
        "explicit_type": lambda: RelativeLiftPrior(
            type="relative_lift", distribution=Normal(mu=0.0, sigma=0.1)
        ),
        "other_type": lambda: RelativeLiftPrior(
            type="log_lift", distribution=Normal(mu=0.0, sigma=0.1)
        ),
        "tagged_mapping": lambda: RelativeLiftPrior(
            distribution={"type": "student_t", "nu": 4, "scale": 0.1}
        ),
        "untagged_mapping": lambda: RelativeLiftPrior(distribution={"mu": 0.0, "sigma": 0.1}),
        "nested_wrapper": lambda: RelativeLiftPrior(distribution=REL_NORMAL),
        "missing_distribution": lambda: RelativeLiftPrior(),
        "none": lambda: RelativeLiftPrior(distribution=None),
        "number": lambda: RelativeLiftPrior(distribution=0.1),
        "extra_field": lambda: RelativeLiftPrior(
            distribution=Normal(mu=0.0, sigma=0.1), truncate=True
        ),
        "frozen": lambda: setattr(REL_NORMAL, "distribution", Normal(mu=0.0, sigma=0.2)),
    }
    return {name: declare_brief(build) for name, build in cases.items()}


@call("option.alpha", "plan alpha sets the posterior level; two primaries split it")
def option_alpha():
    frame = units()

    def at(alpha: Any, primary: Any = "revenue") -> Any:
        try:
            plan = AnalysisPlan(primary=primary, alpha=alpha)
        except Exception as error:
            return {"plan": {"$raised": raised(error)}}
        metrics = [REVENUE_UP, conversion_metric(preferred_direction="increase")]
        return each_prior(
            lambda prior: summary(frame, metrics, prior, plan=plan),
            {name: PRIORS[name] for name in ("log_student_t", "relative_normal")},
        )

    return {
        "default_0.05": at(0.05),
        "typical_0.10": at(0.10),
        "small_0.001": at(0.001),
        "lower_end": at(1e-12),
        "upper_end": at(0.999),
        "zero": at(0.0),
        "one": at(1.0),
        "split_over_two_primaries": at(0.05, ("revenue", "converted")),
    }


@call("option.alternative", "a one-sided plan doubles the posterior interval's alpha")
def option_alternative():
    frame = units()

    def at(alternative: str, direction: str) -> Any:
        try:
            plan = AnalysisPlan(primary="revenue", alternative=alternative)
        except Exception as error:
            return {"plan": {"$raised": raised(error)}}
        metric = mean_metric(preferred_direction=direction)
        return each_prior(
            lambda prior: summary(frame, [metric], prior, plan=plan),
            {name: PRIORS[name] for name in ("log_mixture", "relative_student_t")},
        )

    return {
        "two_sided": at("two-sided", "increase"),
        "greater": at("greater", "increase"),
        "less_on_decrease": at("less", "decrease"),
        "less_on_increase": at("less", "increase"),
        "unknown": at("better", "increase"),
    }


@call("option.preferred_direction", "direction decides the favourable side of every accessor")
def option_preferred_direction():
    frame = units()
    out: dict[str, Any] = {}
    for direction in ("increase", "decrease", "neutral", None):
        metric = mean_metric() if direction is None else mean_metric(preferred_direction=direction)
        out[str(direction)] = each_prior(
            lambda prior, m=metric: summary(frame, [m], prior, reading={"lines": True})
        )
    return out


@call("option.margins", "a guardrail margin moves the null of prob_favorable; margin_abs voids it")
def option_margins():
    frame = units()
    metrics = [REVENUE_UP, conversion_metric(preferred_direction="increase")]

    def at(**margin: float) -> Any:
        plan = AnalysisPlan(
            primary="converted", guardrails=(ExperimentMetric(metric="revenue", **margin),)
        )
        return each_prior(lambda prior: summary(frame, metrics, prior, plan=plan))

    return {
        "relative_margin_2_percent": at(margin=0.02),
        "relative_margin_50_percent": at(margin=0.5),
        "absolute_margin": at(margin_abs=0.5),
    }


@call("option.law_settings", "infer_lift: alpha, alternative, direction and nulls with a prior")
def option_law_settings():
    out: dict[str, Any] = {}
    for name, prior in PRIORS.items():
        out[name] = {
            "default": brief(*TYPICAL, prior),
            "alpha_0.10": brief(*TYPICAL, prior, alpha=0.10),
            "alpha_1e-12": brief(*TYPICAL, prior, alpha=1e-12),
            "alpha_0.4999": brief(*TYPICAL, prior, alpha=0.4999, alternative="greater"),
            "alpha_zero": brief(*TYPICAL, prior, alpha=0.0),
            "alpha_one": brief(*TYPICAL, prior, alpha=1.0),
            "greater": brief(*TYPICAL, prior, alternative="greater"),
            "less": brief(*TYPICAL, prior, alternative="less"),
            "increase": brief(*TYPICAL, prior, preferred_direction="increase"),
            "decrease": brief(*TYPICAL, prior, preferred_direction="decrease"),
            "neutral": brief(*TYPICAL, prior, preferred_direction="neutral"),
            "null_lift_0.1_increase": brief(
                *TYPICAL, prior, null_lift=0.1, preferred_direction="increase"
            ),
            "null_lift_-0.1_decrease": brief(
                *TYPICAL, prior, null_lift=-0.1, preferred_direction="decrease"
            ),
            "null_lift_total_loss": brief(*TYPICAL, prior, null_lift=-1.0),
            "null_lift_nan": brief(*TYPICAL, prior, null_lift=math.nan),
            "null_abs": brief(
                *TYPICAL,
                prior,
                null_abs=0.5,
                abs_diff=2.0,
                abs_se=0.6,
                preferred_direction="increase",
            ),
            "null_abs_infinite": brief(*TYPICAL, prior, null_abs=math.inf),
        }
    return out


# --------------------------------------------------------------------------------------
# query.*: the probability accessors and their thresholds.
# --------------------------------------------------------------------------------------

BEYOND_SWEEP = (
    0.0,
    0.05,
    -0.5,
    -1.0,
    math.nextafter(-1.0, 0.0),
    -2.0,
    10.0,
    1e300,
    math.inf,
    -math.inf,
    math.nan,
)
WITHIN_SWEEP = (
    0.0,
    math.nextafter(0.0, 1.0),
    1e-9,
    0.05,
    0.5,
    math.nextafter(1.0, 0.0),
    1.0,
    1.5,
    -0.05,
    math.nan,
)


@call("query.thresholds", "prob_beyond and prob_within at, inside and outside their domains")
def query_thresholds():
    return each_prior(
        lambda prior: law(
            *TYPICAL,
            prior,
            row=False,
            preferred_direction="increase",
            beyond=BEYOND_SWEEP,
            within=WITHIN_SWEEP,
        )
    )


@call("query.small_tails", "tiny favourable probabilities are read from the direct tail")
def query_small_tails():
    out: dict[str, Any] = {}
    for name, prior in PRIORS.items():
        out[name] = {
            "strong_increase_read_as_decrease": brief(
                math.log(1.5), 0.01, prior, preferred_direction="decrease"
            ),
            "strong_decrease_read_as_increase": brief(
                math.log(0.6), 0.01, prior, preferred_direction="increase"
            ),
            "strong_increase": brief(math.log(1.5), 0.01, prior, preferred_direction="increase"),
        }
    return out


@call("query.without_posterior", "accessors of a row that has no prior return None")
def query_without_posterior():
    return {
        "law": law(*TYPICAL, None, beyond=BEYOND_SWEEP, within=WITHIN_SWEEP),
        "run": summary(units(), four_kinds()),
    }


# --------------------------------------------------------------------------------------
# missing.*: every way a posterior, or one query of it, comes back unavailable.
# --------------------------------------------------------------------------------------


def conversions(control: tuple[int, int], treatment: tuple[int, int]) -> pl.DataFrame:
    """Unit rows for (units, successes) in each arm."""
    (n_c, s_c), (n_t, s_t) = control, treatment
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n_c + n_t)],
            "variant": [C] * n_c + [T] * n_t,
            "converted": [1] * s_c + [0] * (n_c - s_c) + [1] * s_t + [0] * (n_t - s_t),
        }
    )


AVAILABILITY_PRIORS = {name: PRIORS[name] for name in ("log_student_t", "relative_normal")}


@call("missing.conversion_counts", "binary counts that leave sampling usable and no posterior")
def missing_conversion_counts():
    tables = {
        "dense": ((400, 120), (400, 150)),
        "sparse": ((200, 3), (200, 9)),
        "small": ((30, 2), (30, 5)),
        "zero_successes_treatment": ((50, 10), (50, 0)),
        "zero_successes_control": ((50, 0), (50, 10)),
        "all_successes_both": ((50, 50), (50, 50)),
        "all_successes_treatment": ((50, 40), (50, 50)),
    }
    metric = conversion_metric(preferred_direction="increase")
    return {
        name: each_prior(
            lambda prior, t=table: summary(
                conversions(*t), [metric], prior, reading={"lines": True}
            ),
            AVAILABILITY_PRIORS,
        )
        for name, table in tables.items()
    }


def two_arm(control: Sequence[float], treatment: Sequence[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(len(control) + len(treatment))],
            "variant": [C] * len(control) + [T] * len(treatment),
            "revenue": [*control, *treatment],
        }
    )


@call("missing.mean_guards", "means that cannot carry a log-scale likelihood")
def missing_mean_guards():
    frames = {
        "zero_control_mean": two_arm([-1.0, 1.0] * 10, [2.0, 4.0] * 10),
        "negative_control_mean": two_arm([-3.0, -1.0] * 10, [2.0, 4.0] * 10),
        "negative_treatment_mean": two_arm([2.0, 4.0] * 10, [-3.0, -1.0] * 10),
        "no_variance_control": two_arm([5.0] * 20, [2.0, 4.0] * 10),
        "no_variance_both": two_arm([5.0] * 20, [6.0] * 20),
        "noisy_small": two_arm([0.1, 100.0, 0.2, 50.0], [0.1, 300.0, 5.0, 1.0]),
        "one_control_unit": two_arm([1.0], [2.0, 3.0]),
    }
    return {
        name: each_prior(
            lambda prior, f=frame: summary(f, [REVENUE_UP], prior, reading={"lines": True}),
            AVAILABILITY_PRIORS,
        )
        for name, frame in frames.items()
    }


PRE = CupedCovariate(name="pre_revenue", kind="continuous")
COUNTRY = CupedCovariate(name="country", kind="categorical")


@call("missing.multicovariate_cuped", "a multicovariate CUPED row keeps sampling, no posterior")
def missing_multicovariate_cuped():
    method = Method.cuped_multicovariate(name="linear", covariates=(PRE, COUNTRY))
    return {
        "decision": each_prior(
            lambda prior: summary(
                units(),
                [mean_metric(decision_method=method, preferred_direction="increase")],
                prior,
                reading={"lines": True},
            )
        ),
        "sensitivity": summary(
            units(),
            [mean_metric(sensitivity_methods=(method,), preferred_direction="increase")],
            REL_NORMAL,
        ),
        "no_prior": summary(
            units(), [mean_metric(decision_method=method, preferred_direction="increase")]
        ),
    }


@call("missing.relative_construction", "relative posteriors the numerics decline to construct")
def missing_relative_construction():
    far = RelativeLiftPrior(
        distribution=MixturePrior(weights=(0.5, 0.5), means=(-50.0, 50.0), sigmas=(1e-3, 1e-3))
    )
    return {
        "normal_se_1e-9": law(math.log(1.2), 1e-9, REL_NORMAL),
        "mixture_se_1e-9": law(math.log(1.2), 1e-9, REL_MIX),
        "mixture_far_modes": law(0.0, 0.05, far),
        "student_t_se_1e-300": law(math.log(1.2), 1e-300, REL_T),
        "normal_tiny_prior_se_1e-300": law(
            math.log(1.2), 1e-300, RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=1e-300))
        ),
        "log_scale_same_inputs": {
            "normal_se_1e-9": law(math.log(1.2), 1e-9, LOG_NORMAL),
            "student_t_se_1e-300": law(math.log(1.2), 1e-300, LOG_T),
        },
        "relative_point_overflows": law(710.0, 0.1, REL_NORMAL),
        "relative_point_at_floor": law(-40.0, 1e-6, REL_NORMAL),
    }


@call("missing.query_unavailable", "one query fails; the posterior and its other queries stay")
def missing_query_unavailable():
    def projected(log_rr: float, se: float, prior: Any, **options: Any) -> Any:
        arm = se / math.sqrt(2.0)
        row = infer_lift(
            "revenue",
            T,
            "unadjusted",
            log_rr,
            arm,
            arm,
            prior=prior,
            method_role="decision",
            **options,
        )
        return {
            "summary": attempt(lambda: summaries(row)),
            "reads": reads(row, beyond=(0.0, 1e300, -1e300), within=WITHIN),
            "table": attempt(lambda: posterior_columns([row])),
        }

    heavy = RelativeLiftPrior(distribution=StudentTPrior(nu=1e-6, scale=0.1))
    cauchy = RelativeLiftPrior(distribution=StudentTPrior(nu=1, scale=0.01))
    return {
        "student_t_far_threshold": projected(*TYPICAL, REL_T, preferred_direction="increase"),
        "student_t_loss_nu_1e-6": projected(math.log(1.2), 1e-9, heavy),
        "student_t_loss_nu_1": projected(
            math.log(1.2), 1e-9, cauchy, preferred_direction="decrease"
        ),
        "normal_far_threshold": projected(*TYPICAL, REL_NORMAL, preferred_direction="increase"),
        "log_student_t_far_threshold": projected(*TYPICAL, LOG_T, preferred_direction="increase"),
    }


# --------------------------------------------------------------------------------------
# refusal.*: declarations, run arguments and the routes that take no prior.
# --------------------------------------------------------------------------------------


@call(
    "refusal.metric_declaration",
    "MetricSpec(prior=...) and ExperimentMetric(prior=...): accepted shapes",
)
def refusal_metric_declaration():
    relative = {
        "type": "relative_lift",
        "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
    }
    values: dict[str, Any] = {
        "normal": LOG_NORMAL,
        "relative_normal": REL_NORMAL,
        "relative_student_t": REL_T,
        "relative_mixture": REL_MIX,
        "student_t": LOG_T,
        "mixture": LOG_MIX,
        "mapping_normal": {"mu": 0.0, "sigma": 0.05},
        "mapping_relative": relative,
        "mapping_tagged_normal": {"type": "normal", "mu": 0.0, "sigma": 0.05},
        "mapping_tagged_student_t": {"type": "student_t", "nu": 4, "scale": 0.1},
        "mapping_untagged_student_t": {"nu": 4, "scale": 0.1},
        "mapping_distribution_only": {"distribution": relative["distribution"]},
        "mapping_sigma_zero": {"mu": 0.0, "sigma": 0.0},
        "mapping_extra": {"mu": 0.0, "sigma": 0.05, "nu": 4},
        "text": "normal",
        "number": 0.1,
        "none": None,
    }
    return {
        name: {
            "metric_spec": attempt(lambda v=value: MetricSpec(name="revenue", prior=v).prior),
            "experiment_metric": attempt(
                lambda v=value: ExperimentMetric(metric="revenue", prior=v).prior
            ),
        }
        for name, value in values.items()
    }


@call("refusal.run_argument", "run(prior=...) with a value that is not a prior declaration")
def refusal_run_argument():
    values: dict[str, Any] = {
        "text": "normal",
        "number": 0.1,
        "mapping": {"mu": 0.0, "sigma": 0.1},
        "tagged_mapping": {
            "type": "relative_lift",
            "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
        },
        "tuple": (0.0, 0.1),
        "class_not_instance": Normal,
    }
    return {name: summary(guide_frame(), [REVENUE_UP], value) for name, value in values.items()}


def sequential_plan(kind: str, primary: str) -> AnalysisPlan:
    return AnalysisPlan(primary=primary, inference=InferenceSpec(kind=kind))


@call("refusal.sequential", "a prior with registered sequential inference, each way it is declared")
def refusal_sequential():
    frame = units()
    options = {"design": HALF, "exposure_date": "day"}
    declared = mean_metric(prior=REL_NORMAL)
    declared_rate = conversion_metric(prior=LOG_NORMAL)
    return {
        "asymptotic_mean_run_prior": each_prior(
            lambda prior: summary(
                frame,
                [mean_metric()],
                prior,
                plan=sequential_plan("asymptotic_mean", "revenue"),
                **options,
            )
        ),
        "always_valid_run_prior": summary(
            frame,
            [conversion_metric()],
            REL_NORMAL,
            plan=sequential_plan("always_valid", "converted"),
            **options,
        ),
        "asymptotic_mean_metric_prior": summary(
            frame, [declared], plan=sequential_plan("asymptotic_mean", "revenue"), **options
        ),
        "always_valid_metric_prior": summary(
            frame, [declared_rate], plan=sequential_plan("always_valid", "converted"), **options
        ),
        "metric_prior_cleared_at_run": summary(
            frame, [declared], None, plan=sequential_plan("asymptotic_mean", "revenue"), **options
        ),
        "no_prior": summary(
            frame, [mean_metric()], plan=sequential_plan("asymptotic_mean", "revenue"), **options
        ),
        "law_inference_spec": attempt(
            lambda: infer_lift(
                "revenue",
                T,
                "unadjusted",
                0.1,
                0.03,
                0.03,
                prior=REL_NORMAL,
                inference_spec=InferenceSpec(kind="asymptotic_mean"),
                method_role="decision",
            )
        ),
    }


@call("refusal.cluster", "a prior with a declared cluster, each way it is declared")
def refusal_cluster():
    frame = units()
    return {
        "run_prior": each_prior(lambda prior: summary(frame, [REVENUE_UP], prior, cluster="store")),
        "metric_prior": summary(frame, [mean_metric(prior=LOG_NORMAL)], cluster="store"),
        "metric_prior_cleared_at_run": summary(
            frame, [mean_metric(prior=LOG_NORMAL)], None, cluster="store"
        ),
        "no_prior": summary(frame, [REVENUE_UP], cluster="store"),
        "law_cluster_reference": {
            name: law(0.1, 0.05, prior, row=False, dof=10.0, n_clusters=12)
            for name, prior in PRIORS.items()
        },
        "law_welch_reference": {
            name: law(0.1, 0.05, prior, row=False, arm_ns=(50, 50))
            for name, prior in PRIORS.items()
        },
    }


@call(
    "refusal.finite_sample_conversion",
    "conversion_inference with a prior: auto runs, finite_sample refuses",
)
def refusal_finite_sample_conversion():
    frame = conversions((400, 120), (400, 150))
    out: dict[str, Any] = {}
    for route in ("auto", "finite_sample"):
        method = Method.unadjusted(name="unadjusted", conversion_inference=route)
        out[route] = {
            "run_prior": each_prior(
                lambda prior, m=method: summary(
                    frame, [conversion_metric(decision_method=m)], prior
                ),
                AVAILABILITY_PRIORS,
            ),
            "metric_prior": summary(
                frame, [conversion_metric(decision_method=method, prior=REL_NORMAL)]
            ),
            "no_prior": summary(frame, [conversion_metric(decision_method=method)]),
        }
    return out


def switchback_rows() -> list[dict[str, Any]]:
    """Twelve units, four cycles of two periods; half the unit-cycles run treatment first."""
    rows = []
    for unit in range(12):
        for cycle in range(4):
            first = T if (unit + cycle) % 2 else C
            for period, arm in enumerate((first, C if first == T else T)):
                rows.append(
                    {
                        "unit": f"u{unit:02d}",
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "group": arm,
                        "revenue": 10.0
                        + unit
                        + 0.5 * cycle
                        + (2.0 if arm == T else 0.0)
                        + ((unit * 7 + cycle * 3 + period) % 5) * 0.3,
                    }
                )
    return rows


@call("refusal.switchback", "no prior, Normal included, on a switchback contrast")
def refusal_switchback():
    def bound() -> Any:
        return from_switchback_frame(
            pl.DataFrame(switchback_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"revenue": "mean"},
            identification=HALF,
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(
                    washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
                ),
            ),
        )

    def attempt_run(**options: Any) -> Any:
        try:
            experiment, reader = bound()
        except Exception as error:
            return {"bind": {"$raised": raised(error)}}
        with reader:
            try:
                result = run(experiment, reader, **options)
            except Exception as error:
                return {"run": {"$raised": raised(error)}}
            return {"readout": attempt(lambda: result.readout().to_frame(backend="polars"))}

    out = {name: attempt_run(prior=prior) for name, prior in PRIORS.items()}
    out["prior_none"] = attempt_run(prior=None)
    out["omitted"] = attempt_run()
    return out


def observational_frame() -> pl.DataFrame:
    """Units that chose treatment with a propensity rising in two covariates."""
    rng = random.Random(29)
    rows = []
    for index in range(1200):
        tenure = 360.0 * math.exp(0.5 * _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12)))
        tier = float(int(rng.random() * 3))
        logit = -1.2 + 0.004 * (tenure - 360.0) + 0.5 * (tier - 1.0)
        treated = rng.random() < 1.0 / (1.0 + math.exp(-logit))
        noise = 4.0 * _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))
        revenue = (20.0 + 0.02 * tenure + 4.0 * tier) * (1.05 if treated else 1.0) + noise
        rows.append(
            {
                "user_id": f"u{index}",
                "variant": "opted_in" if treated else C,
                "revenue": revenue,
                "tenure_days": tenure,
                "plan_tier_rank": tier,
            }
        )
    return pl.DataFrame(rows)


@call("combo.observational", "observational design: unwrapped Normal runs, the others refuse")
def combo_observational():
    design = increment.Observational(
        control_group=C,
        adjustment=increment.AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
    )
    frame = observational_frame()
    out = {
        "relative_scale": each_prior(
            lambda prior: summary(frame, {"revenue": "mean"}, prior, design=design)
        ),
        "absolute_scale": each_prior(
            lambda prior: summary(
                frame,
                {"revenue": "mean"},
                prior,
                design=design,
                reading={"run_options": {"value_scale": {"revenue": "absolute"}}},
            )
        ),
        "no_prior": summary(frame, {"revenue": "mean"}, design=design),
    }
    return out


def encouragement_frame() -> pd.DataFrame:
    """docs/guides/encouragement.md: half the encouraged units take up; treatment adds 3."""
    n = 400
    clicked = np.concatenate([np.zeros(200), np.ones(100), np.zeros(100)])
    return pd.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(n)],
            "variant": ["control"] * 200 + ["encouraged"] * 200,
            "clicked": clicked,
            "revenue": 8.0 + 3.0 * clicked + np.tile([-1.0, 1.0], 200),
        }
    )


@call("combo.encouragement", "encouragement design: unwrapped Normal runs, the others refuse")
def combo_encouragement():
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        exclusion_restriction=ExclusionRestriction(
            justification="the prompt affects revenue only through help-button clicks"
        ),
    )
    frame = encouragement_frame()
    out = each_prior(lambda prior: summary(frame, {"revenue": "mean"}, prior, design=design))
    out["no_prior"] = summary(frame, {"revenue": "mean"}, design=design)
    return out


@call("combo.cuped", "scalar CUPED as decision and as sensitivity, under each prior")
def combo_cuped():
    cuped = Method.cuped(covariates=PRE)
    frame = units()
    return {
        "decision": each_prior(
            lambda prior: summary(
                frame, [mean_metric(decision_method=cuped, preferred_direction="increase")], prior
            )
        ),
        "sensitivity": each_prior(
            lambda prior: summary(
                frame,
                [mean_metric(sensitivity_methods=(cuped,), preferred_direction="increase")],
                prior,
            )
        ),
        "ratio_decision": summary(
            frame, [ratio_metric(decision_method=cuped, preferred_direction="increase")], REL_T
        ),
    }


@call("combo.winsorized_mean", "a capped mean under each prior")
def combo_winsorized_mean():
    frame = units()
    return {
        "fixed_cap": each_prior(
            lambda prior: summary(
                frame,
                [mean_metric(winsorization={"upper_value": 40.0}, preferred_direction="increase")],
                prior,
            ),
            AVAILABILITY_PRIORS,
        ),
        "percentile_cap": each_prior(
            lambda prior: summary(
                frame,
                [
                    mean_metric(
                        winsorization={"upper_percentile": 0.95}, preferred_direction="increase"
                    )
                ],
                prior,
            ),
            {**AVAILABILITY_PRIORS, "no_prior": "unset"},
        ),
    }


@call("combo.multiplicity", "a prior leaves the family evidence and decisions of a plan unchanged")
def combo_multiplicity():
    frame = units()
    metrics = [
        REVENUE_UP,
        ratio_metric(preferred_direction="increase"),
        conversion_metric(preferred_direction="increase"),
    ]
    plan = AnalysisPlan(primary="revenue", secondaries=("revenue_per_order", "converted"), q=0.10)
    reading = {"full": True}
    return {
        "no_prior": summary(frame, metrics, plan=plan, reading=reading),
        "relative_student_t": summary(frame, metrics, REL_T, plan=plan, reading=reading),
        "log_mixture": summary(frame, metrics, LOG_MIX, plan=plan, reading=reading),
    }


@call("combo.sequential_rows", "posterior accessors of a sequential row")
def combo_sequential_rows():
    return summary(
        units(),
        [mean_metric(preferred_direction="increase")],
        plan=sequential_plan("asymptotic_mean", "revenue"),
        design=HALF,
        exposure_date="day",
    )


# --------------------------------------------------------------------------------------
# library.*: each dataframe library in and out.
# --------------------------------------------------------------------------------------


@call("library.in_and_out", "polars, pandas and pyarrow frames in; each backend out")
def library_in_and_out():
    columns = unit_columns(120, 17)
    frames = {
        "polars": lambda: pl.DataFrame(columns),
        "pandas": lambda: pd.DataFrame(columns),
        "pyarrow": lambda: pa.table(columns),
    }
    out: dict[str, Any] = {}
    for source, build in frames.items():
        for backend in ("polars", "pandas", "pyarrow"):
            out[f"{source}_to_{backend}"] = each_prior(
                lambda prior, b=build, be=backend: summary(
                    b(),
                    [REVENUE_UP, conversion_metric()],
                    prior,
                    reading={"backend": be},
                ),
                {name: PRIORS[name] for name in ("relative_student_t", "log_mixture")},
            )
    return out


# --------------------------------------------------------------------------------------
# edge.*: missing data and numeric edges of the inputs, under a prior.
# --------------------------------------------------------------------------------------

EDGE_PRIORS = {
    name: PRIORS[name] for name in ("log_student_t", "relative_normal", "relative_student_t")
}


def edge(frame: Any, metrics: Any = None) -> Any:
    return each_prior(lambda prior: summary(frame, metrics or [REVENUE_UP], prior), EDGE_PRIORS)


@call("edge.row_order", "the same rows in another order")
def edge_row_order():
    columns = unit_columns(200, 19)
    order = list(range(200))
    random.Random(5).shuffle(order)
    shuffled = {name: [values[i] for i in order] for name, values in columns.items()}
    kinds = [REVENUE_UP, ratio_metric(), conversion_metric()]
    return {
        "as_generated": edge(pl.DataFrame(columns), kinds),
        "shuffled": edge(pl.DataFrame(shuffled), kinds),
        "reversed": edge(pl.DataFrame({n: v[::-1] for n, v in columns.items()}), kinds),
    }


@call("edge.large_values", "large offsets, integers above 2**53, values near overflow")
def edge_large_values():
    base = unit_columns(120, 23)

    def with_revenue(values: Sequence[Any], **more: Any) -> pl.DataFrame:
        return pl.DataFrame({**base, "revenue": list(values)}, **more)

    big = 2**53
    return {
        "offset_1e9": edge(with_revenue([1e9 + v for v in base["revenue"]])),
        "offset_1e15": edge(with_revenue([1e15 + v for v in base["revenue"]])),
        "scaled_1e150": edge(with_revenue([1e150 * v for v in base["revenue"]])),
        "scaled_1e-150": edge(with_revenue([1e-150 * v for v in base["revenue"]])),
        "near_overflow_1e300": edge(with_revenue([1e300 * v for v in base["revenue"]])),
        "integers_above_2**53": edge(
            with_revenue(
                [
                    big + 1 + index % 7 + (3 if arm == T else 0)
                    for index, arm in enumerate(base["variant"])
                ]
            )
        ),
        "integers_small": edge(with_revenue([int(v) for v in base["revenue"]])),
    }


@call("edge.decimal_and_missing", "decimal outcomes; null outcomes under each missing policy")
def edge_decimal_and_missing():
    base = unit_columns(120, 23)
    decimals = [Decimal(f"{value:.2f}") for value in base["revenue"]]
    holes = [None if index % 9 == 0 else value for index, value in enumerate(base["revenue"])]
    out: dict[str, Any] = {
        "decimal": edge(pl.DataFrame({**base, "revenue": decimals})),
        "decimal_as_float": edge(pl.DataFrame({**base, "revenue": [float(d) for d in decimals]})),
    }
    for policy in ("error", "zero", "skip", "impute", "drop"):
        out[f"missing_{policy}"] = attempt(
            lambda p=policy: edge(
                pl.DataFrame({**base, "revenue": holes}),
                [mean_metric(missing=p, preferred_direction="increase")],
            )
        )
    out["nan_outcome"] = edge(
        pl.DataFrame(
            {**base, "revenue": [math.nan if i == 3 else v for i, v in enumerate(base["revenue"])]}
        )
    )
    out["infinite_outcome"] = edge(
        pl.DataFrame(
            {**base, "revenue": [math.inf if i == 3 else v for i, v in enumerate(base["revenue"])]}
        )
    )
    return out


@call("edge.law_extremes", "infer_lift at extreme log ratios and standard errors, each prior")
def edge_law_extremes():
    cases = {
        "no_effect": (0.0, 0.05),
        "se_at_guard": (math.log(1.2), 0.499),
        "se_past_guard": (math.log(1.2), 0.5),
        "se_zero": (math.log(1.2), 0.0),
        "se_infinite": (math.log(1.2), math.inf),
        "se_1e-6": (math.log(1.2), 1e-6),
        "tiny_effect_tiny_se": (1e-12, 1e-14),
        "huge_gain": (5.0, 0.3),
        "near_total_loss": (-5.0, 0.3),
        "log_rr_40": (40.0, 0.01),
        "log_rr_nan": (math.nan, 0.05),
    }
    return {
        name: {prior_name: brief(*args, prior) for prior_name, prior in PRIORS.items()}
        for name, args in cases.items()
    }


@call("edge.law_extreme_priors", "extreme declarations at a typical likelihood")
def edge_law_extreme_priors():
    declarations = {
        "normal_tiny_sigma": Normal(mu=0.0, sigma=1e-300),
        "normal_far_center": Normal(mu=50.0, sigma=1e-3),
        "normal_huge": Normal(mu=1e300, sigma=1e300),
        "normal_below_total_loss": Normal(mu=-3.0, sigma=0.5),
        "student_t_huge_scale": StudentTPrior(nu=4, scale=1e300),
        "student_t_cauchy": StudentTPrior(nu=1, scale=0.01),
        "student_t_nu_1e-6": StudentTPrior(nu=1e-6, scale=0.1),
        "mixture_far_modes": MixturePrior(
            weights=(0.5, 0.5), means=(-50.0, 50.0), sigmas=(1e-3, 1e-3)
        ),
        "mixture_tiny_weight": MixturePrior(
            weights=(1e-300, 1.0 - 1e-300), means=(0.0, 0.2), sigmas=(0.05, 0.1)
        ),
        "mixture_scales_apart": MixturePrior(
            weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(1e-200, 1e200)
        ),
        "mixture_bimodal": MixturePrior(weights=(0.5, 0.5), means=(-0.3, 0.3), sigmas=(0.02, 0.02)),
    }
    out: dict[str, Any] = {}
    for name, prior in declarations.items():
        out[name] = {
            "log": brief(*TYPICAL, prior, preferred_direction="decrease"),
            "relative": brief(
                *TYPICAL, RelativeLiftPrior(distribution=prior), preferred_direction="decrease"
            ),
            "relative_wide_se": brief(
                math.log(1.2),
                0.499,
                RelativeLiftPrior(distribution=prior),
                preferred_direction="increase",
            ),
        }
    return out


# --------------------------------------------------------------------------------------
# state.*: what is kept between calls: a declared prior over several runs, and saved
# results read back.
# --------------------------------------------------------------------------------------


@call(
    "state.declared_prior_over_runs",
    "a declared prior: inherited, overridden, cleared, inherited again",
)
def state_declared_prior_over_runs():
    metrics = [
        mean_metric(prior=LOG_NORMAL, preferred_direction="increase"),
        conversion_metric(prior=REL_NORMAL),
        ratio_metric(),
    ]
    experiment, reader = from_frame(
        units(), shape="summary", unit="user_id", group="variant", control=C, metrics=metrics
    )
    steps = (
        ("1_omitted", {}),
        ("2_override_differs", {"prior": REL_T}),
        ("3_cleared", {"prior": None}),
        ("4_omitted_again", {}),
        ("5_override_equals_one_declaration", {"prior": LOG_NORMAL}),
        ("6_override_unwrapped_mixture", {"prior": LOG_MIX}),
        ("7_omitted_after_all", {}),
    )
    return {
        name: record(lambda o=options: read(experiment, reader, run_options=o))
        for name, options in steps
    }


def roundtrips(row: Any) -> dict[str, Any]:
    """One row through JSON, a Python dump, pickle and deepcopy; the accessors of each copy."""
    copies = {
        "json": lambda: type(row).model_validate_json(row.model_dump_json()),
        "python": lambda: type(row).model_validate(row.model_dump()),
        "json_mode_python": lambda: type(row).model_validate(row.model_dump(mode="json")),
        "pickle": lambda: pickle.loads(pickle.dumps(row)),
        "deepcopy": lambda: copy.deepcopy(row),
    }
    out: dict[str, Any] = {"original": {"row": norm(row), "reads": reads(row)}}
    for name, build in copies.items():
        try:
            other = build()
        except Exception as error:
            out[name] = {"$raised": raised(error)}
            continue
        out[name] = {
            "equal": other == row,
            "reads": reads(other),
            "summary": norm(summaries(other)),
        }
    return out


def one_result(prior: Any, frame: Any = None, metrics: Any = None) -> Any:
    experiment, reader = from_frame(
        units(160, 31) if frame is None else frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control=C,
        metrics=metrics or [REVENUE_UP],
    )
    return run(experiment, reader, prior=prior)


@call("state.row_replay", "a saved row replays its retained update: JSON, dump, pickle, deepcopy")
def state_row_replay():
    out = each_prior(lambda prior: roundtrips(next(iter(one_result(prior).readout()))))
    unavailable = law(math.log(1.2), 1e-9, REL_NORMAL)
    out["unavailable_relative"] = unavailable
    out["unavailable_relative_copies"] = attempt(
        lambda: roundtrips(
            infer_lift(
                "revenue",
                T,
                "unadjusted",
                math.log(1.2),
                1e-9 / math.sqrt(2.0),
                1e-9 / math.sqrt(2.0),
                prior=REL_NORMAL,
                method_role="decision",
            )
        )
    )
    return out


@call("state.collection_replay", "a saved collection read back through results.ReadoutResults")
def state_collection_replay():
    from increment.results import ReadoutResults

    def replay(prior: Any) -> Any:
        rows = one_result(prior, metrics=[REVENUE_UP, conversion_metric()]).readout()
        text = rows.model_dump_json()
        loaded = ReadoutResults.model_validate_json(text)
        again = ReadoutResults.model_validate_json(loaded.model_dump_json())
        return {
            "saved": describe(rows),
            "loaded": describe(loaded),
            "loaded_twice": describe(again),
            "same_text": again.model_dump_json() == loaded.model_dump_json(),
            "pickle": describe(pickle.loads(pickle.dumps(rows))),
        }

    return each_prior(lambda prior: attempt(lambda: replay(prior)))


def envelope_views(envelope: Any) -> dict[str, Any]:
    return {
        "cells": attempt(lambda: envelope.cells),
        "posterior_lines": attempt(
            lambda: [line for line in render(envelope, "full").splitlines() if "posterior" in line]
        ),
        "table": attempt(
            lambda: posterior_columns([cell.retained_row() for cell in envelope.cells])
        ),
    }


@call(
    "state.envelope_replay",
    "a result envelope through its payload, JSON and Arrow, three times over",
)
def state_envelope_replay():
    def replay(prior: Any) -> Any:
        envelope = one_result(prior, metrics=[REVENUE_UP, conversion_metric()]).envelope
        payload = json.loads(json.dumps(envelope.to_payload()))
        first = AnalysisEnvelope.from_payload(payload)
        second = AnalysisEnvelope.from_payload(json.loads(json.dumps(first.to_payload())))
        third = AnalysisEnvelope.from_arrow(second.to_arrow())
        return {
            "original": envelope_views(envelope),
            "payload": attempt(lambda: payload),
            "from_payload": envelope_views(first),
            "from_payload_twice": envelope_views(second),
            "from_arrow": envelope_views(third),
            "payload_stable": first.to_payload() == second.to_payload(),
        }

    return each_prior(lambda prior: attempt(lambda: replay(prior)))


def with_queries(payload: Any, queries: Any, cell: int = 0) -> Any:
    edited = json.loads(json.dumps(payload))
    edited["cells"][cell]["posterior_queries"] = queries
    return edited


@call(
    "state.recorded_queries",
    "recorded posterior queries of a saved envelope: kept, exported, refused",
)
def state_recorded_queries():
    payload = json.loads(json.dumps(one_result(REL_T).envelope.to_payload()))
    unavailable = {
        "value": None,
        "operation": "quantile",
        "parameters": {"probability": 0.975},
        "code": "estimation.posterior.numerical_unavailable",
        "context": {"operation": "quantile", "reason": "accuracy_unresolved", "probability": 0.975},
    }
    nested = {
        "value": None,
        "operation": "risk_if_shipped",
        "parameters": {},
        "code": "estimation.posterior.numerical_unavailable",
        "context": {"reason": "result_unrepresentable", "state": {"weights": [0.5, 0.5]}},
    }
    kept = [
        {"value": 0.14, "operation": "quantile", "parameters": {"probability": 0.5}},
        unavailable,
        nested,
        {"value": 0.98, "operation": "chance_to_beat", "parameters": {}},
        {"value": 0.98, "operation": "chance_to_beat_favorable", "parameters": {}},
        {"value": 1e-4, "operation": "risk_if_shipped", "parameters": {}},
        {"value": None, "operation": "risk_if_shipped_favorable", "parameters": {}},
    ]

    def loaded(queries: Any) -> Any:
        envelope = AnalysisEnvelope.from_payload(with_queries(payload, queries))
        back = AnalysisEnvelope.from_payload(json.loads(json.dumps(envelope.to_payload())))
        arrow = AnalysisEnvelope.from_arrow(envelope.to_arrow())
        return {
            "queries": [cell.posterior_queries for cell in envelope.cells],
            "after_payload": [cell.posterior_queries for cell in back.cells],
            "after_arrow": [cell.posterior_queries for cell in arrow.cells],
            "query_lines": [
                line for line in render(envelope, "brief").splitlines() if "posterior query" in line
            ],
        }

    refused = {
        "unknown_operation": [{"value": 0.1, "operation": "mean", "parameters": {}}],
        "quantile_without_probability": [{"value": 0.1, "operation": "quantile", "parameters": {}}],
        "quantile_probability_one": [
            {"value": 0.1, "operation": "quantile", "parameters": {"probability": 1.0}}
        ],
        "quantile_probability_zero": [
            {"value": 0.1, "operation": "quantile", "parameters": {"probability": 0.0}}
        ],
        "quantile_probability_text": [
            {"value": 0.1, "operation": "quantile", "parameters": {"probability": "0.5"}}
        ],
        "quantile_probability_bool": [
            {"value": 0.1, "operation": "quantile", "parameters": {"probability": True}}
        ],
        "quantile_extra_parameter": [
            {
                "value": 0.1,
                "operation": "quantile",
                "parameters": {"probability": 0.5, "scale": "log"},
            }
        ],
        "chance_with_parameter": [
            {"value": 0.1, "operation": "chance_to_beat", "parameters": {"threshold": 0.0}}
        ],
        "infinite_value": [{"value": "Infinity", "operation": "chance_to_beat", "parameters": {}}],
        "extra_field": [
            {"value": 0.1, "operation": "chance_to_beat", "parameters": {}, "note": "x"}
        ],
        "not_a_list_of_mappings": ["chance_to_beat"],
    }
    return {
        "kept": attempt(lambda: loaded(kept)),
        "refused": {
            name: attempt(lambda q=queries: loaded(q)) for name, queries in refused.items()
        },
        "built_cell": attempt(
            lambda: (
                ResultCell.from_payload(with_queries(payload, kept)["cells"][0]).posterior_queries
            )
        ),
    }


def edited_row(row: Any, **changes: Any) -> Any:
    """The JSON of a saved row with fields replaced, read back."""
    payload = json.loads(row.model_dump_json())
    for name, value in changes.items():
        if callable(value):
            payload[name] = value(payload[name])
        else:
            payload[name] = value
    return LiftEstimate.model_validate_json(json.dumps(payload))


@call(
    "state.edited_rows",
    "saved rows whose posterior state was edited: refused, or replayed as edited",
)
def state_edited_rows():
    rows = {name: next(iter(one_result(prior).readout())) for name, prior in PRIORS.items()}

    def components(change: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[Any], Any]:
        return lambda value: change(dict(value))

    edits: dict[str, Callable[[], Any]] = {
        "mixture_weights_not_one": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(lambda c: {**c, "weights": [0.5, 0.6]}),
        ),
        "mixture_weights_within_1e-9": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(
                lambda c: {**c, "weights": [c["weights"][0], c["weights"][1] + 5e-10]}
            ),
        ),
        "mixture_zero_weight_kept": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(lambda c: {**c, "weights": [0.0, 1.0]}),
        ),
        "mixture_lengths_differ": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(lambda c: {**c, "means": c["means"][:1]}),
        ),
        "mixture_negative_weight": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(lambda c: {**c, "weights": [-0.5, 1.5]}),
        ),
        "mixture_zero_sigma": lambda: edited_row(
            rows["log_mixture"],
            posterior_components=components(lambda c: {**c, "sigmas": [0.0, c["sigmas"][1]]}),
        ),
        "mixture_empty": lambda: edited_row(
            rows["log_mixture"],
            posterior_components={"weights": [], "means": [], "sigmas": []},
        ),
        "mixture_components_text": lambda: edited_row(
            rows["log_mixture"], posterior_components="not json"
        ),
        "mixture_components_removed": lambda: edited_row(
            rows["log_mixture"], posterior_components=None
        ),
        "mixture_means_moved": lambda: edited_row(
            rows["relative_mixture"],
            posterior_components=components(lambda c: {**c, "means": [0.5, 0.6]}),
        ),
        "normal_latent_moved": lambda: edited_row(
            rows["relative_normal"], posterior_latent_mean=0.5, posterior_latent_sd=0.01
        ),
        "normal_latent_sd_zero": lambda: edited_row(rows["log_normal"], posterior_latent_sd=0.0),
        "normal_latent_removed": lambda: edited_row(rows["log_normal"], posterior_latent_mean=None),
        "relative_model_removed": lambda: edited_row(
            rows["relative_normal"], posterior_relative_model=None
        ),
        "relative_model_on_log_row": lambda: edited_row(
            rows["log_normal"],
            posterior_relative_model=json.loads(rows["relative_normal"].model_dump_json())[
                "posterior_relative_model"
            ],
        ),
        "relative_scale_log": lambda: edited_row(rows["relative_normal"], posterior_scale="log"),
        "relative_model_family_mismatch": lambda: edited_row(
            rows["relative_normal"], posterior_model="mixture"
        ),
        "relative_model_unknown_version": lambda: edited_row(
            rows["relative_normal"],
            posterior_relative_model=lambda value: {**value, "version": 2},
        ),
        "student_t_state_prior_differs": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {
                **value,
                "prior": {**value["prior"], "scale": 0.2},
            },
        ),
        "student_t_state_likelihood_moved": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {**value, "likelihood_point": 0.5},
        ),
        "student_t_state_removed": lambda: edited_row(
            rows["relative_student_t"], posterior_student_t_state=None
        ),
        "student_t_state_unknown_version": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {**value, "version": 2},
        ),
        "student_t_state_extra_prior_field": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {
                **value,
                "prior": {**value["prior"], "mu": 0.1},
            },
        ),
        "student_t_state_se_zero": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {**value, "likelihood_se": 0.0},
        ),
        "student_t_k_changed_everywhere": lambda: edited_row(
            rows["relative_student_t"],
            posterior_student_t_state=lambda value: {**value, "prior": {**value["prior"], "k": 3}},
            prior_spec=lambda value: {
                **value,
                "distribution": {**value["distribution"], "k": 3},
            },
        ),
        "available_without_model": lambda: edited_row(rows["log_normal"], posterior_model=None),
        "available_without_interval": lambda: edited_row(rows["log_normal"], posterior_lb=None),
        "unavailable_with_state": lambda: edited_row(rows["log_normal"], posterior_available=False),
        "unavailable_flag_none_with_state": lambda: edited_row(
            rows["log_normal"], posterior_available=None
        ),
        "prior_spec_on_normal_row": lambda: edited_row(
            rows["log_normal"], prior_spec={"nu": 4.0, "scale": 0.1, "k": 80}
        ),
        "prior_spec_removed_from_mixture": lambda: edited_row(
            rows["log_student_t"], prior_spec=None
        ),
        "prior_spec_unknown_tag": lambda: edited_row(
            rows["relative_normal"], prior_spec={"type": "absolute_lift", "distribution": {}}
        ),
        "posterior_estimate_infinite": lambda: edited_row(
            rows["log_normal"], posterior_estimate="Infinity"
        ),
        "unknown_model": lambda: edited_row(rows["log_normal"], posterior_model="laplace"),
        "untouched": lambda: edited_row(rows["relative_student_t"]),
    }
    out: dict[str, Any] = {}
    for name, build in edits.items():
        try:
            row = build()
        except Exception as error:
            out[name] = {"$raised": raised(error)}
            continue
        out[name] = {"summary": norm(summaries(row)), "reads": reads(row)}
    return out


@call(
    "state.moments_export",
    "a declared prior survives a moments export; overrides act on the reload",
)
def state_moments_export():
    metrics = [
        mean_metric(prior=REL_NORMAL, preferred_direction="increase"),
        conversion_metric(prior=LOG_NORMAL),
        ratio_metric(),
    ]
    experiment, reader = from_frame(
        units(), shape="summary", unit="user_id", group="variant", control=C, metrics=metrics
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        rows = pq.read_table(path).to_pylist()
    out: dict[str, Any] = {
        "source": read(experiment, reader),
        "exported_columns": sorted(rows[0]),
    }

    def reload(declared: Any, **options: Any) -> Any:
        try:
            pair = from_moments(rows, metrics=declared, control=C)
        except Exception as error:
            return {"bind": {"$raised": raised(error)}}
        return read(*pair, run_options=options)

    plain = [mean_metric(preferred_direction="increase"), conversion_metric(), ratio_metric()]
    out["reload_same_declarations"] = {
        "1_omitted": reload(metrics),
        "2_override": reload(metrics, prior=LOG_T),
        "3_cleared": reload(metrics, prior=None),
        "4_omitted_again": reload(metrics),
    }
    out["reload_without_declared_priors"] = {
        "omitted": reload(plain),
        "override": reload(plain, prior=REL_MIX),
    }
    out["reload_other_declared_prior"] = reload(
        [
            mean_metric(prior=LOG_NORMAL, preferred_direction="increase"),
            conversion_metric(),
            ratio_metric(),
        ]
    )
    return out


# --------------------------------------------------------------------------------------
# directed.*: one call per behaviour that the calls above reach once or not at all.
# --------------------------------------------------------------------------------------


def saved_state(point: float, se: float, nu: float = 4.0, scale: float = 0.1) -> Any:
    """A saved relative Student-t row whose defining state and declaration were replaced."""
    row = next(iter(one_result(REL_T).readout()))
    return edited_row(
        row,
        preferred_direction="decrease",
        posterior_student_t_state=lambda value: {
            **value,
            "likelihood_point": point,
            "likelihood_se": se,
            "prior": {"nu": nu, "scale": scale, "k": 80},
        },
        prior_spec=lambda value: {
            **value,
            "distribution": {**value["distribution"], "nu": nu, "scale": scale},
        },
    )


def queried(build: Callable[[], Any], **thresholds: Any) -> Any:
    """The accessors and table columns of a row read back from edited saved state."""
    try:
        row = build()
    except Exception as error:
        return {"$raised": raised(error)}
    return {
        "summary": norm(summaries(row)),
        "reads": reads(row, **thresholds),
        "table": attempt(lambda: posterior_columns([row])),
    }


@call("directed.saved_state_queries", "queries of saved rows whose retained state is extreme")
def directed_saved_state_queries():
    rows = {name: next(iter(one_result(prior).readout())) for name, prior in PRIORS.items()}
    top = sys.float_info.max
    return {
        "relative_normal_difference_overflows": queried(
            lambda: edited_row(
                rows["relative_normal"], posterior_latent_mean=-1.7e308, posterior_latent_sd=1e300
            ),
            beyond=(1.7e308, -1.7e308),
        ),
        "relative_normal_loss_overflows": queried(
            lambda: edited_row(
                rows["relative_normal"],
                posterior_latent_mean=top,
                posterior_latent_sd=1e308,
                preferred_direction="decrease",
            )
        ),
        "relative_mixture_loss_overflows": queried(
            lambda: edited_row(
                rows["relative_mixture"],
                preferred_direction="decrease",
                posterior_components=lambda c: {**c, "means": [top, top], "sigmas": [1e308, 1e308]},
            )
        ),
        "log_normal_loss_is_infinite": queried(
            lambda: edited_row(
                rows["log_normal"], posterior_latent_mean=800.0, preferred_direction="decrease"
            )
        ),
        "log_mixture_loss_is_infinite": queried(
            lambda: edited_row(
                rows["log_mixture"],
                preferred_direction="decrease",
                posterior_components=lambda c: {**c, "means": [800.0, 0.0]},
            )
        ),
        "student_t_prior_scale_infinite": queried(
            lambda: edited_row(
                rows["relative_student_t"],
                posterior_student_t_state=lambda value: {
                    **value,
                    "prior": {**value["prior"], "scale": "Infinity"},
                },
            )
        ),
        "student_t_standardized_overflows": queried(lambda: saved_state(1e300, 1e-300)),
        "student_t_loss_overflows": queried(lambda: saved_state(top, 1e307, scale=1e308)),
        "student_t_far_likelihood": queried(lambda: saved_state(1e150, 1.0)),
        "student_t_bimodal_mixing": {
            name: queried(lambda a=args: saved_state(*a))
            for name, args in {
                "nu_half": (1.0, 0.1, 0.5, 0.01),
                "nu_one": (0.5, 0.05, 1.0, 1e-3),
                "nu_two": (3.0, 0.3, 2.0, 0.05),
            }.items()
        },
    }


@call("directed.construction_guards", "likelihoods and declarations at the edge of what constructs")
def directed_construction_guards():
    top = sys.float_info.max
    return {
        "interval_narrower_than_a_float": brief(
            5.0,
            0.3,
            RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=1e6)),
            within=(math.nextafter(0.0, 1.0), 1e-300, 0.05),
        ),
        "normal_upper_limit_overflows": brief(
            709.0, 0.01, RelativeLiftPrior(distribution=Normal(mu=top, sigma=1e303))
        ),
        "student_t_median_exactly_zero": brief(
            0.0, 0.05, RelativeLiftPrior(distribution=StudentTPrior(nu=4, scale=0.01))
        ),
        "student_t_scale_below_se": brief(
            math.log(1.2), 0.05, RelativeLiftPrior(distribution=StudentTPrior(nu=4, scale=0.01))
        ),
        "student_t_huge_point_and_scale": brief(
            709.0, 0.01, RelativeLiftPrior(distribution=StudentTPrior(nu=4, scale=1e305))
        ),
        "student_t_k_ignored": {
            name: brief(
                *TYPICAL, RelativeLiftPrior(distribution=StudentTPrior(nu=4, scale=0.1, k=k))
            )
            for name, k in (("k2", 2), ("k80", 80), ("k200", 200))
        },
    }


def daily_rows(columns: Mapping[str, Sequence[Any]]) -> pd.DataFrame:
    """The unit rows of ``unit_columns`` as a one-day panel."""
    day = dt.date(2025, 1, 10)
    return pd.DataFrame({**columns, "date": [day] * len(columns["user_id"])})


@call("directed.panel_refusals", "the refused prior combinations again, on a daily panel")
def directed_panel_refusals():
    frame = daily_rows(unit_columns(200, 37))
    finite = Method.unadjusted(name="unadjusted", conversion_inference="finite_sample")

    def panel(metrics: Any, prior: Any = "unset", **more: Any) -> Any:
        return summary(frame, metrics, prior, shape="panel", date="date", **more)

    return {
        "accepted": panel([REVENUE_UP], REL_NORMAL),
        "cluster_run_prior": panel([REVENUE_UP], REL_NORMAL, cluster="store"),
        "cluster_metric_prior": panel([mean_metric(prior=REL_T)], cluster="store"),
        "cluster_no_prior": panel([REVENUE_UP], cluster="store"),
        "finite_sample_run_prior": panel([conversion_metric(decision_method=finite)], LOG_MIX),
        "finite_sample_metric_prior": panel(
            [conversion_metric(decision_method=finite, prior=LOG_NORMAL)]
        ),
        "percentile_cap_run_prior": panel(
            [mean_metric(winsorization={"upper_percentile": 0.95})], REL_NORMAL
        ),
        "percentile_cap_metric_prior": panel(
            [mean_metric(winsorization={"upper_percentile": 0.95}, prior=LOG_NORMAL)]
        ),
        "not_a_prior": panel([REVENUE_UP], "normal"),
        "plan_binding": panel(
            [REVENUE_UP],
            plan=AnalysisPlan(
                primary=ExperimentMetric(metric="revenue", prior={"mu": 0.0, "sigma": 0.05})
            ),
        ),
    }


@call("directed.design_metric_priors", "declared per-metric priors on the non-randomized designs")
def directed_design_metric_priors():
    observational = increment.Observational(
        control_group=C,
        adjustment=increment.AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
    )
    encouragement = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        exclusion_restriction=ExclusionRestriction(
            justification="the prompt affects revenue only through help-button clicks"
        ),
    )
    priors = {"log_normal": LOG_NORMAL, "relative_normal": REL_NORMAL}
    return {
        "observational": {
            name: summary(observational_frame(), [mean_metric(prior=prior)], design=observational)
            for name, prior in priors.items()
        },
        "encouragement": {
            name: summary(encouragement_frame(), [mean_metric(prior=prior)], design=encouragement)
            for name, prior in priors.items()
        },
    }


@call("directed.mixture_validation", "each mixture check reached through a payload")
def directed_mixture_validation():
    payloads = {
        "empty": ([], [], []),
        "lengths_differ": ([0.5, 0.5], [0.0], [0.02, 0.2]),
        "zero_weight": ([0.0, 1.0], [0.0, 0.0], [0.02, 0.2]),
        "zero_sigma": ([0.5, 0.5], [0.0, 0.0], [0.0, 0.2]),
        "infinite_mean": ([0.5, 0.5], [0.0, math.inf], [0.02, 0.2]),
        "sum_1e-9_exceeded": ([0.5, 0.5 + 2e-9], [0.0, 0.0], [0.02, 0.2]),
        "sum_1e-9_kept": ([0.5, 0.5 + 5e-10], [0.0, 0.0], [0.02, 0.2]),
    }

    def mapping(parts: Any) -> dict[str, Any]:
        return dict(zip(("weights", "means", "sigmas"), parts, strict=True))

    return {
        name: {
            "unwrapped": attempt(lambda p=parts: prior_from_payload(mapping(p))),
            "relative": attempt(
                lambda p=parts: (
                    MetricSpec(
                        name="revenue",
                        prior={
                            "type": "relative_lift",
                            "distribution": {"type": "normal_mixture", **mapping(p)},
                        },
                    ).prior
                )
            ),
        }
        for name, parts in payloads.items()
    }


@call("directed.decimal_outcomes", "decimal outcomes from pandas, pyarrow and one-scale polars")
def directed_decimal_outcomes():
    base = unit_columns(120, 23)
    decimals = [Decimal(f"{value:.2f}") for value in base["revenue"]]
    typed = pl.Series("revenue", decimals, dtype=pl.Decimal(18, 2))
    return {
        "pandas_objects": edge(pd.DataFrame({**base, "revenue": decimals})),
        "pyarrow_decimal128": edge(
            pa.table({**base, "revenue": pa.array(decimals, pa.decimal128(18, 2))})
        ),
        "polars_decimal_18_2": edge(pl.DataFrame({**base, "revenue": typed})),
    }


@call(
    "directed.unavailable_rows_replayed",
    "unavailable posteriors and edited state in saved collections",
)
def directed_unavailable_rows_replayed():
    from increment.results import ReadoutResults

    frames = {
        "one_arm_without_variance": two_arm([5.0] * 20, [2.0, 4.0] * 10),
        "no_variance": two_arm([5.0] * 20, [6.0] * 20),
    }

    def replayed(frame: Any) -> Any:
        rows = one_result(REL_NORMAL, frame=frame).readout()
        return {
            "saved": describe(rows),
            "loaded": describe(ReadoutResults.model_validate_json(rows.model_dump_json())),
        }

    def edited(change: Callable[[dict[str, Any]], None]) -> Any:
        payload = json.loads(one_result(REL_MIX).readout().model_dump_json())
        change(payload["rows"][0])
        return describe(ReadoutResults.model_validate_json(json.dumps(payload)))

    return {
        **{name: attempt(lambda f=frame: replayed(f)) for name, frame in frames.items()},
        "collection_state_removed": attempt(
            lambda: edited(lambda row: row.update(posterior_components=None))
        ),
        "collection_flag_cleared": attempt(
            lambda: edited(lambda row: row.update(posterior_available=False))
        ),
        "collection_untouched": attempt(lambda: edited(lambda row: None)),
    }


@call(
    "directed.frame_columns_read_back",
    "the JSON text columns of a result frame, read back into a row",
)
def directed_frame_columns_read_back():
    columns = (
        "prior_spec",
        "posterior_components",
        "posterior_relative_model",
        "posterior_student_t_state",
    )

    def read_back(prior: Any, backend: str) -> Any:
        rows = one_result(prior).readout()
        frame = rows.to_frame(backend=backend)
        cells = frame.to_dicts()[0] if backend == "polars" else frame.to_dict("records")[0]
        text = {name: cells[name] for name in columns if isinstance(cells.get(name), str)}

        def restore(names: Any, change: Callable[[str], str] = str) -> Any:
            taken = {name: change(text[name]) for name in names if name in text}
            row = LiftEstimate.model_validate(rows[0].model_dump() | taken)
            return {"columns": sorted(taken), "equal": row == rows[0], "reads": reads(row)}

        return {
            "all_columns": attempt(lambda: restore(columns)),
            "each_column": {name: attempt(lambda n=name: restore((n,))) for name in sorted(text)},
            "not_canonical": {
                name: attempt(lambda n=name: restore((n,), lambda value: value + " "))
                for name in sorted(text)
            },
            "not_an_object": {
                name: attempt(lambda n=name: restore((n,), lambda value: "[]"))
                for name in sorted(text)
            },
            "not_json": {
                name: attempt(lambda n=name: restore((n,), lambda value: "prior"))
                for name in sorted(text)
            },
        }

    return {
        backend: each_prior(lambda prior, b=backend: read_back(prior, b))
        for backend in ("polars", "pandas")
    }


@call("directed.absolute_band", "prob_within and prob_beyond on an absolute-scale posterior")
def directed_absolute_band():
    design = increment.Observational(
        control_group=C,
        adjustment=increment.AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
    )
    return summary(
        observational_frame(),
        [mean_metric(preferred_direction="increase")],
        Normal(mu=0.0, sigma=2.0),
        design=design,
        reading={
            "run_options": {"value_scale": {"revenue": "absolute"}},
            "beyond": (0.0, 1.5, -1.0, -5.0),
            "within": (0.0, -1.0, 0.5, 1.0, 3.0),
        },
    )


@call("directed.bimodal_shrinkage", "a tight heavy-tailed relative prior two to four SEs from zero")
def directed_bimodal_shrinkage():
    out: dict[str, Any] = {}
    for nu in (0.5, 1.0, 2.0, 4.0):
        for ratio in (0.05, 0.2):
            for distance in (2.2, 2.8, 3.5):
                se = 0.2 / distance
                prior = RelativeLiftPrior(distribution=StudentTPrior(nu=nu, scale=ratio * se))
                name = f"nu_{nu}_scale_{ratio}_se_at_{distance}_se"
                out[name] = brief(math.log(1.2), se / 1.2, prior, preferred_direction="increase")
    out["stationary_point_exactly_one"] = queried(lambda: saved_state(0.75, 0.25, 4.0, 0.1875))
    return out


@call(
    "directed.inversion_guards", "relative quantiles the inversion declines, or finds at its limits"
)
def directed_inversion_guards():
    top = sys.float_info.max
    # A lower limit that cancels to about zero beside a mean of 5e8.
    point = math.expm1(20.0)
    cancelling = point / (1.0 + point) / _NORMAL.inv_cdf(0.98)

    def mixture(means: tuple[float, float], sigmas: tuple[float, float]) -> Any:
        return RelativeLiftPrior(
            distribution=MixturePrior(weights=(0.5, 0.5), means=means, sigmas=sigmas)
        )

    flat = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=1e300))
    return {
        "normal_limit_cancels": brief(20.0, cancelling, flat, alpha=0.04),
        "mixture_limit_cancels": brief(
            20.0, cancelling, mixture((0.0, 0.0), (1e299, 1e300)), alpha=0.04
        ),
        "mixture_limit_overflows": brief(709.0, 0.01, mixture((top, top), (1e303, 1e303))),
        "mixture_scales_400_decades_apart": brief(700.0, 0.1, mixture((0.0, 0.0), (1e-200, 1e200))),
        "mixture_median_between_modes": brief(0.0, 0.05, mixture((-5.0, 5.0), (1e-3, 1e-3))),
    }


@call("directed.cluster_on_other_designs", "a clustered non-randomized design refuses a prior")
def directed_cluster_on_other_designs():
    def with_site(frame: pd.DataFrame, sites: int) -> pd.DataFrame:
        labels = [f"{arm[0]}{i % sites:02d}" for i, arm in enumerate(frame["variant"])]
        return frame.assign(site=labels)

    observational = increment.Observational(
        control_group=C,
        adjustment=increment.AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
    )
    encouragement = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        exclusion_restriction=ExclusionRestriction(
            justification="the prompt affects revenue only through help-button clicks"
        ),
    )
    columns = observational_frame().to_dict(as_series=False)
    frames = {
        "observational": (with_site(pd.DataFrame(columns), 60), observational),
        "encouragement": (with_site(encouragement_frame(), 40), encouragement),
    }
    priors = {"no_prior": "unset", "log_normal": LOG_NORMAL, "relative_normal": REL_NORMAL}
    return {
        name: each_prior(
            lambda prior, f=frame, d=design: summary(
                f, {"revenue": "mean"}, prior, design=d, cluster="site"
            ),
            priors,
        )
        for name, (frame, design) in frames.items()
    }


@call(
    "directed.override_equals_declaration", "run(prior=...) equal to every declared prior is silent"
)
def directed_override_equals_declaration():
    metrics = [mean_metric(prior=REL_NORMAL, preferred_direction="increase"), conversion_metric()]
    experiment, reader = from_frame(
        units(), shape="summary", unit="user_id", group="variant", control=C, metrics=metrics
    )
    equal = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))
    return {
        "equal": record(lambda: read(experiment, reader, run_options={"prior": equal})),
        "different": record(lambda: read(experiment, reader, run_options={"prior": LOG_NORMAL})),
    }


# --------------------------------------------------------------------------------------
# ingress.*: the same per-unit data through every public way data comes in, for the prior
# rows of docs/reference/capabilities-by-entry-point.md; the warehouse is in-memory DuckDB.
# --------------------------------------------------------------------------------------

EXPOSED_AT = dt.datetime(2025, 1, 10, 9)
STORES = 3
ALL_SEGMENTS = View.breakout(())
PATHS = ("summary", "panel", "definitions", "artifact", "moments")


def warehouse_units(n_per_arm: int = 60) -> list[dict[str, Any]]:
    """One row per unit, in whole numbers a warehouse and a dataframe hold alike.

    A third of control and a quarter of treatment never purchase; ``pre_revenue`` is part
    of ``revenue``, so CUPED has something to remove; ``store`` is a segment in both arms.
    """
    rows = []
    for arm, prefix in ((C, "c"), (T, "t")):
        for i in range(n_per_arm):
            buys = i % (3 if arm == C else 4) != 0
            pre = 3.0 + (i * 7) % 5
            rows.append(
                {
                    "user_id": f"{prefix}{i}",
                    "variant": arm,
                    "store": f"s{(i // 5) % STORES}",
                    "revenue": (2.0 + pre + (arm == T) + i % 5) if buys else 0.0,
                    "converted": int(buys),
                    "sessions": 1 + i % 3,
                    "pre_revenue": pre,
                    "latency": 100.0 + 7.0 * ((i * 5) % 23) + (12.0 if arm == T else 0.0),
                }
            )
    return rows


def _event(unit: Mapping[str, Any], at: dt.datetime, event: str, **values: Any) -> dict[str, Any]:
    return {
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


def warehouse_events(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The events behind ``warehouse_units``: exposure, a pre-period purchase, the in-window
    purchase, sessions and latency, and later rows that keep every window complete."""
    events = []
    for unit in rows:
        events.append(
            _event(unit, EXPOSED_AT, "exposure", group_id=unit["variant"], experiment_id="exp")
        )
        events.append(
            _event(unit, dt.datetime(2025, 1, 5, 9), "purchase", revenue=unit["pre_revenue"])
        )
        if unit["converted"]:
            events.append(
                _event(unit, dt.datetime(2025, 1, 10, 15), "purchase", revenue=unit["revenue"])
            )
        for session in range(unit["sessions"]):
            events.append(
                _event(unit, dt.datetime(2025, 1, 10, 16, session), "session_end", sess=1)
            )
        events.append(
            _event(unit, dt.datetime(2025, 1, 10, 17), "latency", latency=unit["latency"])
        )
        events.append(_event(unit, dt.datetime(2025, 1, 19, 9), "purchase", revenue=0.0))
        events.append(_event(unit, dt.datetime(2025, 1, 19, 9), "session_end", sess=0))
        events.append(_event(unit, dt.datetime(2025, 1, 19, 9), "latency", latency=0.0))
    return events


def unit_panel(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Two days per unit: the exposure day with nothing on it, then the unit's totals."""
    panel = []
    for unit in rows:
        keep = {k: unit[k] for k in ("user_id", "variant", "store", "pre_revenue")}
        exposed = EXPOSED_AT.date()
        panel.append(
            {
                **keep,
                "date": exposed,
                "exposure_date": exposed,
                "revenue": 0.0,
                "sessions": 0,
                "converted": 0,
                "latency": 0.0,
            }
        )
        panel.append(
            {
                **keep,
                "date": exposed + dt.timedelta(days=1),
                "exposure_date": exposed,
                **{k: unit[k] for k in ("revenue", "sessions", "converted", "latency")},
            }
        )
    return pd.DataFrame(panel)


CUPED_BINDING = Method.cuped(
    covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
)


def frame_metrics(kind: str, *, replay: bool = False) -> list[MetricSpec]:
    """The frame paths' declarations for one kind of readout."""
    if kind == "quantile":
        return [
            MetricSpec(
                name="p90_latency",
                type="quantile",
                value_column="latency",
                quantile=0.9,
                preferred_direction="decrease",
            )
        ]
    metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero", preferred_direction="increase"),
        MetricSpec(
            name="purchase_rate",
            type="conversion",
            value_column="converted",
            preferred_direction="increase",
        ),
        MetricSpec(
            name="rps",
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            missing="zero",
            preferred_direction="decrease",
        ),
    ]
    if kind == "fixed":
        metrics.append(
            MetricSpec(
                name="revenue_cuped",
                type="mean",
                value_column="revenue",
                missing="zero",
                preferred_direction="increase",
                sensitivity_methods=() if replay else (CUPED_BINDING,),
            )
        )
    return metrics


def plans(kind: str) -> tuple[AnalysisPlan, AnalysisPlan]:
    """The plan of a definitions experiment and of the frame paths, for one kind of readout."""
    if kind == "quantile":
        plan = AnalysisPlan(secondaries=("p90_latency",))
        return plan, plan
    if kind == "fixed":
        cuped = ExperimentMetric(
            metric="revenue_cuped",
            sensitivity_methods=({"name": "cuped", "variance_reduction": "cuped"},),
        )
        return (
            AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps", cuped)),
            AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps", "revenue_cuped")),
        )
    plan = AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps"))
    return plan, plan


def definitions(kind: str, plan: AnalysisPlan) -> dict[str, Any]:
    """Warehouse definitions over the one ``events`` table, as a mapping YAML also reads."""
    experiment: dict[str, Any] = {
        "name": "exp",
        "exposure": "assignment",
        "unit": "user_id",
        "start": "2025-01-10",
        "end": "2025-01-20",
        "control_group": C,
        "n_pre_periods": 7,
        "plan": plan.model_dump(mode="json"),
    }
    if kind == "breakout":
        experiment["breakouts"] = [{"property": "store"}]

    def simple(kind_: str, name: str, direction: str = "increase", **more: Any) -> dict[str, Any]:
        return {
            "type": kind_,
            "name": name,
            "entity": "user_id",
            "fact": "purchase",
            "window_days": 1,
            "preferred_direction": direction,
            **more,
        }

    if kind == "quantile":
        metrics = [
            {
                "type": "quantile",
                "name": "p90_latency",
                "quantile": 0.9,
                "entity": "user_id",
                "fact": "latency",
                "aggregation": "sum",
                "preferred_direction": "decrease",
            }
        ]
    else:
        metrics = [
            simple("mean", "revenue", aggregation="sum"),
            simple("conversion", "purchase_rate"),
            {
                "type": "ratio",
                "name": "rps",
                "entity": "user_id",
                "preferred_direction": "decrease",
                "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 1},
                "denominator": {"fact": "session_end", "aggregation": "count", "window_days": 1},
            },
        ]
        if kind == "fixed":
            metrics.append(simple("mean", "revenue_cuped", aggregation="sum"))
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
                    {"name": "purchase", "column": "revenue"},
                    {"name": "session_end", "column": "sess"},
                    {"name": "latency", "column": "latency"},
                ],
                "properties": [
                    {"name": "store", "column": "store_id", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": metrics,
        "experiments": [experiment],
    }


def events_table(events: Sequence[Mapping[str, Any]]) -> pa.Table:
    """An Arrow table of events; a column with no value is typed as a number."""
    table = pa.Table.from_pylist(list(events))
    for index, field in enumerate(table.schema):
        if pa.types.is_null(field.type):
            table = table.set_column(index, field.name, table.column(index).cast(pa.float64()))
    return table


# A published artifact is named by two random UUIDs that no public argument fixes. These
# frame columns embed them (or are ordered by a digest of them), so they are not recorded.
ARTIFACT_IDENTITY = ("source_snapshot_id", "family_id", "retained_family", "effective_modes")
ARTIFACT_EXTENSIONS = (
    "cuped_preperiod",
    "breakout_dimension",
    "trigger_population",
    "trigger_measure_stats",
    "assignment_counts",
)


@contextmanager
def warehouse_bound(
    events: Sequence[Mapping[str, Any]],
    declared: Mapping[str, Any],
    *,
    artifact: bool = False,
    **options: Any,
) -> Iterator[tuple[Any, Any]]:
    """``from_definitions`` on a fresh in-memory DuckDB database; with ``artifact``, the
    unit-day artifact published from that binding and adopted through
    ``from_unit_day_artifact``."""
    con = ibis.duckdb.connect()
    try:
        # One thread: DuckDB then adds floats in one order, so two runs agree to the last bit.
        con.raw_sql("SET threads = 1")
        con.create_table("events", events_table(events))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "definitions.yaml").write_text(json.dumps(declared), encoding="utf-8")
            experiment, reader = from_definitions(directory, con, experiment_name="exp", **options)
            if artifact:
                with reader:
                    context = artifacts.artifact_context(experiment, reader)
                    store = artifacts.WarehouseArtifactStore(con, schema_name="artifacts")
                    requests = [
                        entry.request
                        for entry in artifacts.unit_day_artifact_extension_catalog(context)
                        if entry.request.kind in ARTIFACT_EXTENSIONS
                    ]
                    reference = artifacts.publish_unit_day_artifact(
                        experiment, reader, store, extensions=requests
                    )
                experiment, reader = from_unit_day_artifact(
                    store, reference, expected_context=context
                )
            with reader:
                yield experiment, reader
    finally:
        con.disconnect()


@contextmanager
def bound(path: str, kind: str) -> Iterator[tuple[Any, Any]]:
    """One way in for the ``warehouse_units`` data and one kind of readout."""
    rows = warehouse_units()
    definitions_plan, frame_plan = plans(kind)
    breakouts = ("store",) if kind == "breakout" else ()
    if path in ("definitions", "artifact"):
        with warehouse_bound(
            warehouse_events(rows), definitions(kind, definitions_plan), artifact=path == "artifact"
        ) as pair:
            yield pair
        return
    if path == "panel":
        yield from_frame(
            unit_panel(rows),
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            exposure_date="exposure_date",
            control=C,
            metrics=frame_metrics(kind),
            plan=frame_plan,
            breakouts=breakouts,
        )
        return
    summary_pair = from_frame(
        pd.DataFrame(rows),
        shape="summary",
        unit="user_id",
        group="variant",
        control=C,
        metrics=frame_metrics(kind),
        plan=frame_plan,
        breakouts=breakouts,
    )
    if path == "summary":
        yield summary_pair
        return
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "moments.parquet"
        export_moments(*summary_pair, target)
        moments = pq.read_table(target).to_pylist()
    yield from_moments(
        moments, control=C, metrics=frame_metrics(kind, replay=True), plan=frame_plan
    )


def through(
    path: str,
    kind: str,
    priors: Mapping[str, Any],
    *,
    view: Any = None,
    binder: Callable[[str, str], Any] = bound,
) -> Any:
    """Bind once, then one run per prior; a refusal at binding is recorded under ``bind``."""
    drop = ARTIFACT_IDENTITY if path == "artifact" else ()
    try:
        with binder(path, kind) as (experiment, reader):
            return {
                name: read(experiment, reader, view=view, run_options={"prior": prior}, drop=drop)
                for name, prior in priors.items()
            }
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}


LOG_PRIORS = {name: prior for name, prior in PRIORS.items() if name.startswith("log")}
RELATIVE_PRIORS = {name: prior for name, prior in PRIORS.items() if name.startswith("relative")}
ONE_RELATIVE = {"relative_normal": REL_NORMAL}


def _ingress_fixed(path: str) -> None:
    @call(
        f"ingress.{path}.log_priors",
        f"{path}: unwrapped Normal, Student-t and mixture on mean, ratio, conversion, CUPED",
    )
    def _log():
        return through(path, "fixed", LOG_PRIORS)

    @call(
        f"ingress.{path}.relative_priors",
        f"{path}: relative Normal, Student-t and mixture on mean, ratio, conversion, CUPED",
    )
    def _relative():
        return through(path, "fixed", RELATIVE_PRIORS)

    @call(f"ingress.{path}.breakout", f"{path}: relative Normal prior on breakout rows")
    def _breakout():
        return through(path, "breakout", ONE_RELATIVE, view=ALL_SEGMENTS)

    @call(f"ingress.{path}.quantile", f"{path}: relative Normal prior on a quantile")
    def _quantile():
        return through(path, "quantile", ONE_RELATIVE)


for _path in PATHS:
    _ingress_fixed(_path)


@call(
    "directed.moments_cuped", "reloaded moments keep the CUPED row when its binding is redeclared"
)
def directed_moments_cuped():
    _, plan = plans("fixed")
    experiment, reader = from_frame(
        pd.DataFrame(warehouse_units()),
        shape="summary",
        unit="user_id",
        group="variant",
        control=C,
        metrics=frame_metrics("fixed"),
        plan=plan,
    )
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, target)
        moments = pq.read_table(target).to_pylist()
    other = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))

    def reload(binding: Method, prior: Any) -> Any:
        cuped = mean_metric("revenue_cuped", sensitivity_methods=(binding,))
        declared = [*frame_metrics("fixed", replay=True)[:3], cuped]
        pair = from_moments(moments, control=C, metrics=declared, plan=plan)
        return read(*pair, run_options={"prior": prior})

    return {
        "same_binding": each_prior(lambda prior: attempt(lambda: reload(CUPED_BINDING, prior))),
        "other_missing_policy": attempt(lambda: reload(other, REL_NORMAL)),
    }


# Mature retention cohorts: per (arm, store) twenty units exposed on 2025-01-10 and two on
# 2025-01-15, whose day 7-8 band cannot be seen by the 2025-01-20 horizon.
RETENTION = MetricSpec(
    name="d7_retention",
    type="retention",
    value_column="returned",
    threshold_days=(7, 8),
    preferred_direction="increase",
)
RETENTION_PLAN = AnalysisPlan(secondaries=("d7_retention",))


def retention_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Event rows, day-panel rows and unit-summary rows of the retention cohorts."""
    events, panel, totals = [], [], []
    for arm in (C, T):
        for store_index in range(2):
            for index in range(22):
                unit = {"user_id": f"{arm}-{store_index}-{index}", "store": f"s{store_index}"}
                exposed = dt.datetime(2025, 1, 10 if index < 20 else 15, 9)
                returns = index % 5 < (2 if arm == C else 3)
                events.append(_event(unit, exposed, "exposure", group_id=arm, experiment_id="exp"))
                for day in range(10):
                    occurrences = 2 if day == 7 and returns else int(day in (6, 9))
                    for occurrence in range(occurrences):
                        events.append(
                            _event(
                                unit,
                                exposed + dt.timedelta(days=day, hours=occurrence),
                                "purchase",
                                revenue=1.0,
                            )
                        )
                    panel.append(
                        {
                            "user_id": unit["user_id"],
                            "variant": arm,
                            "store": unit["store"],
                            "day": exposed.date() + dt.timedelta(days=day),
                            "exposed_on": exposed.date(),
                            "returned": float(occurrences),
                        }
                    )
                totals.append(
                    {"user_id": unit["user_id"], "variant": arm, "returned": float(returns)}
                )
    return events, panel, totals


@contextmanager
def retention_bound(path: str, kind: str = "retention") -> Iterator[tuple[Any, Any]]:
    events, panel, totals = retention_data()
    if path in ("definitions", "artifact", "moments"):
        declared = definitions("breakout", RETENTION_PLAN)
        declared["experiments"][0].update(end="2025-01-16", observation_end="2025-01-20")
        declared["metrics"] = [
            {
                "type": "retention",
                "name": "d7_retention",
                "entity": "user_id",
                "fact": "purchase",
                "threshold_days": [7, 8],
                "preferred_direction": "increase",
            }
        ]
        with warehouse_bound(events, declared, artifact=path == "artifact") as pair:
            if path != "moments":
                yield pair
                return
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "moments.parquet"
                export_moments(*pair, target)
                moments = pq.read_table(target).to_pylist()
        yield from_moments(moments, control=C, metrics=[RETENTION])
        return
    if path == "panel":
        yield from_frame(
            pd.DataFrame(panel),
            shape="panel",
            unit="user_id",
            group="variant",
            date="day",
            exposure_date="exposed_on",
            observation_end=dt.date(2025, 1, 20),
            metrics=[RETENTION],
            breakouts=["store"],
            plan=RETENTION_PLAN,
            control=C,
        )
        return
    yield from_frame(
        pd.DataFrame(totals),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=[RETENTION],
        plan=RETENTION_PLAN,
        control=C,
    )


def _ingress_retention(path: str) -> None:
    @call(
        f"ingress.{path}.retention_breakout",
        f"{path}: relative Normal prior on mature retention breakouts",
    )
    def _retention():
        return through(path, "retention", ONE_RELATIVE, view=ALL_SEGMENTS, binder=retention_bound)


for _path in PATHS:
    _ingress_retention(_path)


def triggered_events() -> list[dict[str, Any]]:
    """Twelve units per arm; each sees the triggering surface on the exposure day or the
    next, and the later half purchases again after it."""
    rows = warehouse_units(12)
    events = warehouse_events(rows)
    for unit in rows:
        index = int(unit["user_id"][1:])
        seen = {"group_id": unit["variant"], "experiment_id": "exp"}
        events.append(
            _event(
                unit, dt.datetime(2025, 1, 10 if index % 2 == 0 else 11, 10), "saw_surface", **seen
            )
        )
        if index % 2 == 1:
            events.append(
                _event(
                    unit,
                    dt.datetime(2025, 1, 11, 15),
                    "purchase",
                    revenue=float(8 + (unit["variant"] == T) + index % 4),
                    sess=1,
                    **seen,
                )
            )
    return events


@contextmanager
def triggered_bound(path: str, kind: str = "triggered") -> Iterator[tuple[Any, Any]]:
    declared = definitions("breakout", AnalysisPlan(primary="revenue"))
    declared["experiments"][0].pop("breakouts")
    declared["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    declared["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    declared["experiments"][0]["trigger"] = "saw_surface"
    cutoff = dt.datetime(2025, 1, 19, 23, 59, tzinfo=dt.UTC)
    evidence = artifacts.SourceSnapshotEvidence(
        observation_cutoff_ts=cutoff, complete_through_by_feed={"events": cutoff}
    )
    with warehouse_bound(
        triggered_events(),
        declared,
        artifact=path == "artifact",
        source_snapshot_evidence=evidence,
    ) as pair:
        yield pair


def day_view(grain: str) -> View:
    return View(view=grain, grain=grain, values=False, population="triggered")


def _ingress_triggered(path: str) -> None:
    @call(
        f"ingress.{path}.triggered_daily", f"{path}: relative Normal prior on triggered daily lift"
    )
    def _daily():
        return through(
            path, "triggered", ONE_RELATIVE, view=day_view("daily"), binder=triggered_bound
        )

    @call(
        f"ingress.{path}.triggered_asof", f"{path}: relative Normal prior on triggered as-of lift"
    )
    def _asof():
        return through(
            path, "triggered", ONE_RELATIVE, view=day_view("asof"), binder=triggered_bound
        )


for _path in ("definitions", "artifact"):
    _ingress_triggered(_path)


@call(
    "ingress.definitions.declared_priors",
    "definitions: per-metric priors bound in the plan, then overridden",
)
def ingress_definitions_declared_priors():
    tagged = {
        "type": "relative_lift",
        "distribution": {"type": "student_t", "nu": 4, "scale": 0.10, "k": 80},
    }
    plan = AnalysisPlan(
        q=0.10,
        secondaries=(
            ExperimentMetric(metric="revenue", prior=tagged),
            ExperimentMetric(metric="purchase_rate", prior={"mu": 0.0, "sigma": 0.05}),
            "rps",
        ),
    )
    try:
        with warehouse_bound(
            warehouse_events(warehouse_units()), definitions("breakout", plan) | {}
        ) as (experiment, reader):
            return {
                "1_omitted": record(lambda: read(experiment, reader)),
                "2_override": record(
                    lambda: read(experiment, reader, run_options={"prior": LOG_MIX})
                ),
                "3_cleared": record(lambda: read(experiment, reader, run_options={"prior": None})),
                "4_omitted_again": record(lambda: read(experiment, reader)),
            }
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}


@call("ingress.frame.plan_binding_prior", "frames: a prior bound in the plan entry is refused")
def ingress_frame_plan_binding_prior():
    plan = AnalysisPlan(
        primary=ExperimentMetric(metric="revenue", prior={"mu": 0.0, "sigma": 0.05})
    )
    return {
        "summary": summary(units(), [REVENUE_UP], plan=plan),
        "run_prior_too": summary(units(), [REVENUE_UP], REL_NORMAL, plan=plan),
    }


# --------------------------------------------------------------------------------------
# directed.*, appended for the method note: rules that the calls above never reach.
# --------------------------------------------------------------------------------------


@call(
    "directed.student_t_fallback_search",
    "relative Student-t quantiles whose first root is refined, or lies between two floats",
)
def directed_student_t_fallback_search():
    x = math.log(1.2)

    def at(se: float, scale: float, nu: float = 1.0, **options: Any) -> Any:
        prior = RelativeLiftPrior(distribution=StudentTPrior(nu=nu, scale=scale))
        return brief(x, se, prior, preferred_direction="increase", **options)

    return {
        "second_search": at(2e-7, 1e-7),
        "second_search_small_tail": at(2e-9, 1e-9, alpha=1e-12),
        "root_between_two_floats": at(2e-9, 0.05, nu=4.0),
        "coordinate_loses_the_bracket": at(1e-16, 5e-17),
        "se_below_one_float": at(1e-17, 5e-18),
        "limit_past_the_largest_float": brief(
            709.0,
            0.45,
            RelativeLiftPrior(distribution=StudentTPrior(nu=4.0, scale=1e308)),
            alpha=0.4999,
            alternative="greater",
        ),
    }


@call(
    "directed.selected_secondaries",
    "secondaries reissued after selection: the posterior is cut at the reissued level too",
)
def directed_selected_secondaries():
    frame = units(400, 41, lifts={T: 0.30}, rates={C: 0.30, T: 0.52})
    metrics = [
        REVENUE_UP,
        mean_metric("pre_revenue", preferred_direction="increase"),
        mean_metric("orders", preferred_direction="increase"),
        conversion_metric(preferred_direction="increase"),
    ]
    names = tuple(metric.name for metric in metrics)
    return {
        alternative: each_prior(
            lambda prior, a=alternative: summary(
                frame,
                metrics,
                prior,
                plan=AnalysisPlan(secondaries=names, q=0.05, alternative=a),
            )
        )
        for alternative in ("two-sided", "greater")
    }


@call(
    "directed.segments_with_priors",
    "priors on segments: every family, selected segments, and segments without a posterior",
)
def directed_segments_with_priors():
    strong = units(400, 41, lifts={T: 0.30}, rates={C: 0.30, T: 0.52})
    metrics = [REVENUE_UP, ratio_metric(), conversion_metric(preferred_direction="decrease")]
    base = unit_columns(160, 43)
    fixed = {("CA", C): 5.0, ("CA", T): 7.0, ("GB", T): 9.0}
    keys = list(zip(base["country"], base["variant"], strict=True))
    revenue = [fixed.get(key, v) for key, v in zip(keys, base["revenue"], strict=True)]
    lone = keys.index(("US", T))
    keep = [i for i, key in enumerate(keys) if key != ("US", T) or i == lone]
    columns = {**base, "revenue": revenue}
    failing = pl.DataFrame({name: [values[i] for i in keep] for name, values in columns.items()})
    options = {"breakouts": ("country",), "reading": {"view": ALL_SEGMENTS}}
    failed = {"relative_normal": REL_NORMAL, "log_student_t": LOG_T, "no_prior": None}
    return {
        "selected": each_prior(lambda prior: summary(strong, metrics, prior, **options)),
        "failing": each_prior(
            lambda prior: summary(failing, [REVENUE_UP], prior, **options), failed
        ),
    }


@call("directed.conversion_edges", "one-unit conversion arms, and a margin in percentage points")
def directed_conversion_edges():
    rate = conversion_metric(preferred_direction="increase")
    tables = {
        "one_unit_each": ((1, 1), (1, 1)),
        "one_unit_treatment": ((50, 20), (1, 1)),
        "one_unit_control": ((1, 1), (50, 20)),
    }
    plan = AnalysisPlan(
        primary="revenue", guardrails=(ExperimentMetric(metric="converted", margin_abs=0.05),)
    )
    return {
        **{
            name: each_prior(
                lambda prior, t=table: summary(conversions(*t), [rate], prior), AVAILABILITY_PRIORS
            )
            for name, table in tables.items()
        },
        "absolute_margin": each_prior(
            lambda prior: summary(units(), [REVENUE_UP, rate], prior, plan=plan),
            AVAILABILITY_PRIORS,
        ),
    }


@call(
    "directed.adjusted_contrasts",
    "a Normal prior on AIPW and DML, on a weak control mean, and on methods of two scales",
)
def directed_adjusted_contrasts():
    design = increment.Observational(
        control_group=C,
        adjustment=increment.AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
    )
    frame = observational_frame()
    weak = frame.with_columns(revenue=pl.col("revenue") - 31.5)
    second = frame.with_columns(other=pl.col("revenue") + 1.0)

    def by(name: str, metric: str = "revenue", **more: Any) -> MetricSpec:
        return mean_metric(metric, decision_method=Method(name=name), **more)

    both = [by("iptw", sensitivity_methods=(Method(name="unadjusted"),))]
    return {
        "aipw": summary(
            frame, [by("aipw", preferred_direction="increase")], LOG_NORMAL, design=design
        ),
        "dml": summary(
            frame, [by("dml", preferred_direction="decrease")], LOG_NORMAL, design=design
        ),
        "unadjusted": summary(frame, [by("unadjusted")], LOG_NORMAL, design=design),
        "weak_control": summary(weak, {"revenue": "mean"}, LOG_NORMAL, design=design),
        "weak_control_no_prior": summary(weak, {"revenue": "mean"}, design=design),
        "two_scales_one_metric": summary(frame, both, LOG_NORMAL, design=design),
        "two_scales_call_wide": summary(
            second, [by("iptw"), by("unadjusted", "other")], LOG_NORMAL, design=design
        ),
        "two_scales_own_priors": summary(
            second,
            [by("iptw", prior=LOG_NORMAL), by("unadjusted", "other", prior=LOG_NORMAL)],
            design=design,
        ),
        "two_scales_wrapped": summary(frame, both, REL_NORMAL, design=design),
        "two_scales_student_t": summary(frame, both, LOG_T, design=design),
    }


@call(
    "directed.declared_prior_absolute_margin",
    "a margin in the metric's units with a prior declared on the metric, or given to run",
)
def directed_declared_prior_absolute_margin():
    plan = AnalysisPlan(
        primary="converted", guardrails=(ExperimentMetric(metric="revenue", margin_abs=0.5),)
    )
    rate = conversion_metric(preferred_direction="increase")

    def declared(prior: Any, **more: Any) -> Any:
        revenue = mean_metric(prior=prior, preferred_direction="increase")
        return summary(units(), [revenue, rate], plan=plan, **more)

    return {
        "relative_normal": declared(REL_NORMAL),
        "relative_student_t": declared(REL_T),
        "log_normal": declared(LOG_NORMAL),
    }


@call("directed.first_refusal", "which refusal wins when a prior meets a second fault")
def directed_first_refusal():
    frame = units()
    finite = Method.unadjusted(name="unadjusted", conversion_inference="finite_sample")
    capped = mean_metric(winsorization={"upper_percentile": 0.95})
    exact = conversion_metric(decision_method=finite)

    def sequential(metric: MetricSpec) -> Any:
        return summary(
            frame,
            [metric],
            REL_NORMAL,
            plan=sequential_plan("asymptotic_mean", metric.name),
            design=HALF,
            exposure_date="day",
        )

    return {
        "cluster_and_cap": summary(frame, [capped], REL_NORMAL, cluster="store"),
        "cluster_and_finite_sample": summary(frame, [exact], REL_NORMAL, cluster="store"),
        "cap_and_finite_sample": summary(frame, [capped, exact], REL_NORMAL),
        "sequential_and_finite_sample": sequential(exact),
        "sequential_and_cap": sequential(capped),
        "cluster_and_not_a_prior": summary(frame, [REVENUE_UP], "normal", cluster="store"),
        "cap_and_not_a_prior": summary(frame, [capped], "normal"),
    }


@call(
    "directed.moments_prior_precedence",
    "a moments file carries its priors: which one a later declaration replaces",
)
def directed_moments_prior_precedence():
    declared = [mean_metric(prior=REL_NORMAL, preferred_direction="increase"), conversion_metric()]
    experiment, reader = from_frame(
        units(), shape="summary", unit="user_id", group="variant", control=C, metrics=declared
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        rows = pq.read_table(path).to_pylist()
    redeclared = [
        mean_metric(prior=LOG_NORMAL, preferred_direction="increase"),
        conversion_metric(prior=LOG_NORMAL),
    ]
    plain = [mean_metric(preferred_direction="increase"), conversion_metric()]
    plan = AnalysisPlan(primary="revenue")

    def reload(metrics: Any, **options: Any) -> Any:
        try:
            pair = from_moments(rows, metrics=metrics, control=C, **options)
        except Exception as error:
            return {"bind": {"$raised": raised(error)}}
        return read(*pair)

    return {
        "file_plan_redeclared": reload(redeclared),
        "file_plan_plain": reload(plain),
        "new_plan_redeclared": reload(redeclared, plan=plan),
        "new_plan_plain": reload(plain, plan=plan),
    }


@call(
    "directed.failure_reaches_the_run",
    "a posterior that cannot be computed: unwrapped it stops the run, wrapped it costs its row",
)
def directed_failure_reaches_the_run():
    metrics = [REVENUE_UP, conversion_metric()]
    far = MixturePrior(weights=(0.5, 0.5), means=(-50.0, 50.0), sigmas=(1e-3, 1e-3))
    apart = MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(1e-200, 1e200))
    return {
        "log_limit_overflows": summary(units(), metrics, Normal(mu=1000.0, sigma=0.01)),
        "log_inversion_fails": summary(units(), metrics, apart),
        "relative_far_modes": summary(
            two_arm([9.0, 11.0] * 10, [9.0, 11.0] * 10),
            [REVENUE_UP],
            RelativeLiftPrior(distribution=far),
        ),
        "relative_center_unresolved": summary(
            units(), metrics, RelativeLiftPrior(distribution=Normal(mu=1e6, sigma=1e-9))
        ),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
