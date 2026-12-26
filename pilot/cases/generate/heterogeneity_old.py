"""Numeric snapshot of the public behaviour of segment heterogeneity and rollout in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/heterogeneity_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python heterogeneity_old.py write <path.json>   record every call's public output
    python heterogeneity_old.py compare <path>      recompute and print every difference; exit 1 if any
    python heterogeneity_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The feature reads one segment result (``BreakoutEstimates``) and answers three questions:
``segment_heterogeneity`` (do the segment effects differ, pooled and shrunken),
``segment_contrast`` (is segment A different from segment B) and
``segment_rollout_recommendation`` (which segments clear a rollout cost). Its planning side
is ``segment_pairwise_*`` and ``joint_q_power_*`` in ``increment.power``, and its array
functions are public in ``increment.estimation`` and ``increment.estimation.meta``.

Only public entry points are imported: ``increment``, ``increment.artifacts``,
``increment.estimation``, ``increment.estimation.meta``, ``increment.estimators``,
``increment.power``, ``increment.results`` and ``increment.workflows``. Segment rows come
from ``run`` on a dataframe, on warehouse definitions over an in-memory DuckDB database, on
a published artifact, or are built from the public row classes, as a saved row is.
Inputs are literal or seeded; nothing touches the network, a clock or a file outside a
temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import datetime as dt
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from scipy.stats import norm as normal_law
from scipy.stats import t as student_law

from increment import (
    AnalysisPlan,
    Encouragement,
    ExclusionRestriction,
    InferenceSpec,
    Method,
    MethodSpec,
    MetricSpec,
    MultiplicitySpec,
    Randomized,
    UptakeSpec,
    View,
    Winsorization,
    from_definitions,
    from_frame,
    from_moments,
    from_unit_day_artifact,
    load_definitions,
    run,
)
from increment.estimation import (
    MarginalizedSegmentIntervals,
    SegmentRollout,
    cochran_q,
    hksj_pooled_mean,
    marginalized_segment_intervals,
    segment_rollout,
)
from increment.estimation.meta import pairwise_contrast_arrays
from increment.estimators import (
    Normal,
    RelativeLiftPrior,
    segment_contrast,
    segment_heterogeneity,
    segment_rollout_recommendation,
)
from increment.power import (
    ArmPlanningProcedure,
    Baseline,
    PowerDesign,
    joint_q_power_fixed,
    joint_q_power_random,
    segment_pairwise_achieved_power,
    segment_pairwise_minimum_detectable_effect,
    segment_pairwise_required_sample_size,
)
from increment.results import (
    BreakoutEstimate,
    BreakoutEstimates,
    Estimate,
    HeterogeneitySummaries,
    RolloutRecommendations,
    RolloutSegments,
    SegmentEstimate,
    SegmentEstimates,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

ALL_SEGMENTS = View.breakout(())


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user asks of one segment result.
# --------------------------------------------------------------------------------------


def segment_rows(
    frame: Any,
    *,
    view: Any = ALL_SEGMENTS,
    run_options: Mapping[str, Any] | None = None,
    **binding: Any,
) -> Any:
    """Bind a one-row-per-unit frame with ``from_frame`` and return its breakout readout."""
    options = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "control": "control",
        "breakouts": ["country"],
        **binding,
    }
    experiment, reader = from_frame(frame, **options)
    with reader:
        result = run(experiment.with_views(view), reader, views=(view,), **dict(run_options or {}))
        return result.readout(view)


def scoped(rows: Iterable[Any], **fields: Any) -> Any:
    """The rows whose named fields equal the given values, as a ``BreakoutEstimates``."""
    return BreakoutEstimates(
        [row for row in rows if all(getattr(row, k) == v for k, v in fields.items())]
    )


def consumed(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """The fields of each segment row that the feature reads, in the order given."""
    out = []
    for row in rows:
        counts = row.binomial_set
        out.append(
            {
                "metric": row.metric,
                "method": row.method,
                "method_role": row.method_role,
                "group_id": row.group_id,
                "analysis_population": row.analysis_population,
                "dimension": row.dimension,
                "dimension_value": row.dimension_value,
                "source": row.source,
                "estimand": row.estimand,
                "value_scale": row.value_scale,
                "inference": row.inference,
                "alternative": row.alternative,
                "reference_kind": row.reference_kind,
                "reference_df": row.reference_df,
                "dof": row.dof,
                "excluded": row.excluded,
                "discovery": row.discovery,
                "role": row.role,
                "family_axes": row.family_axes,
                "family_q": row.family_q,
                "family_threshold": row.family_threshold,
                "preferred_direction": row.preferred_direction,
                "lift": row.lift,
                "abs_diff": row.abs_diff,
                "abs_se": row.abs_se,
                "abs_reference_kind": row.abs_reference_kind,
                "abs_reference_df": row.abs_reference_df,
                "counts": None
                if counts is None
                else [counts.x_c, counts.n_c, counts.x_t, counts.n_t],
                "sequential": row.sequential_result is not None,
            }
        )
    return out


def heterogeneity(rows: Any, **options: Any) -> dict[str, Any]:
    """``segment_heterogeneity`` as a user reads it: the summary rows and the segment rows."""
    summary, segments = segment_heterogeneity(rows, **options)
    return {"summary": list(summary), "segments": list(segments)}


def rollout(rows: Any, **options: Any) -> dict[str, Any]:
    """``segment_rollout_recommendation``: the recommendation rows and the segment rows."""
    recommendations, segments = segment_rollout_recommendation(rows, **options)
    return {"recommendations": list(recommendations), "segments": list(segments)}


def answers(
    rows: Any,
    *,
    heterogeneity_options: Mapping[str, Mapping[str, Any]] | None = None,
    rollout_options: Mapping[str, Mapping[str, Any]] | None = None,
    pairs: Mapping[str, Callable[[], Any]] | None = None,
    show_input: bool = True,
) -> dict[str, Any]:
    """Every answer the feature gives on one segment result, each recorded or its refusal.

    Each mapping names a sub-result and the keyword options of its call; ``pairs`` names
    contrasts as thunks, because a contrast needs rows scoped to one grouping first. An empty
    mapping reads as none given, so five calls also hold a ``default`` answer nobody meant to
    pin; it is a true answer and stays.
    """
    out: dict[str, Any] = {}
    if show_input:
        out["input"] = attempt(lambda: consumed(rows))
    for name, options in (heterogeneity_options or {"default": {}}).items():
        out[f"heterogeneity:{name}"] = attempt(lambda o=options: heterogeneity(rows, **o))
    for name, options in (rollout_options or {"default": {}}).items():
        out[f"rollout:{name}"] = attempt(lambda o=options: rollout(rows, **o))
    for name, thunk in (pairs or {}).items():
        out[f"contrast:{name}"] = attempt(thunk)
    return out


def read(frame: Any, *, answer: Mapping[str, Any] | None = None, **binding: Any) -> dict[str, Any]:
    """Run a breakout view of ``frame`` and record every answer on its rows."""
    try:
        rows = segment_rows(frame, **binding)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    return answers(rows, **dict(answer or {}))


def pair(rows: Any, a: str, b: str, alpha: float | None = None, **scope: Any) -> Callable[[], Any]:
    """A thunk contrasting segment ``a`` with ``b`` on the rows of one grouping."""
    options = {} if alpha is None else {"alpha": alpha}
    return lambda: segment_contrast(scoped(rows, **scope), a, b, **options)


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit tables, and segment rows built from the public row classes.
# --------------------------------------------------------------------------------------

COUNTRIES = ("US", "GB", "DE")
LIFT = {"US": 0.15, "GB": 0.0, "DE": -0.04, "FR": 0.30, "IT": 0.08, "ES": -0.10}


def units(
    n: int = 1200,
    *,
    seed: int = 7,
    arms: Sequence[str] = ("control", "treatment"),
    countries: Sequence[Any] = COUNTRIES,
    lift: Mapping[Any, float] = LIFT,
) -> dict[str, list[Any]]:
    """Seeded per-unit columns: two segment columns, a mean, a conversion, a ratio, a covariate."""
    rng = np.random.default_rng(seed)
    arm = [arms[i] for i in rng.integers(0, len(arms), n)]
    country = [countries[i] for i in rng.integers(0, len(countries), n)]
    device = [("mobile", "desktop")[i] for i in rng.integers(0, 2, n)]
    pre = rng.gamma(4.0, 5.0, n)
    noise = rng.normal(0.0, 4.0, n)
    uniform = rng.random(n)
    sessions = rng.integers(1, 6, n)
    basket = rng.gamma(2.0, 3.0, n)
    took = rng.random(n)
    effect = [
        0.0 if a == arms[0] else lift.get(c, 0.0) * (1 + arms.index(a)) / 2
        for a, c in zip(arm, country, strict=True)
    ]
    return {
        "unit": [f"u{i:05d}" for i in range(n)],
        "arm": arm,
        "country": country,
        "device": device,
        "revenue": [
            round(float((12.0 + 0.6 * p + e) * (1 + s)), 6)
            for p, e, s in zip(pre, noise, effect, strict=True)
        ],
        "converted": [int(u < 0.30 * (1 + 2 * s)) for u, s in zip(uniform, effect, strict=True)],
        "orders": [
            round(float(k * b * (1 + s)), 6)
            for k, b, s in zip(sessions, basket, effect, strict=True)
        ],
        "sessions": [int(k) for k in sessions],
        "pre_revenue": [round(float(p), 6) for p in pre],
        "took_up": [
            int((a != arms[0] and u < 0.7) or u < 0.1) for a, u in zip(arm, took, strict=True)
        ],
    }


def table(columns: Mapping[str, Sequence[Any]], backend: str = "polars") -> Any:
    """The same columns as a polars, pandas or pyarrow table."""
    if backend == "polars":
        return pl.DataFrame(dict(columns))
    if backend == "pandas":
        return pd.DataFrame(dict(columns))
    return pa.table(dict(columns))


def keep(columns: Mapping[str, Sequence[Any]], rows: Sequence[int]) -> dict[str, list[Any]]:
    """The named rows of a column table, in the order given."""
    return {name: [values[i] for i in rows] for name, values in columns.items()}


def dense_conversions(n: int = 60000, seed: int = 5) -> dict[str, list[Any]]:
    """A conversion with thousands of successes and failures in every segment and arm."""
    rng = np.random.default_rng(seed)
    arm = np.where(rng.random(n) < 0.5, "treatment", "control")
    country = rng.choice(list(COUNTRIES), n)
    rate = 0.3 * (1 + np.array([LIFT[c] for c in country]) * (arm == "treatment"))
    return {
        "unit": [f"u{i:05d}" for i in range(n)],
        "arm": arm.tolist(),
        "country": country.tolist(),
        "converted": (rng.random(n) < rate).astype(int).tolist(),
    }


def plan(correction: str | None = None, q: float | None = None, **fields: Any) -> Any:
    """A plan whose segmented views use the named correction."""
    if correction is None:
        return AnalysisPlan(**fields)
    spec = (
        MultiplicitySpec(correction=correction)
        if q is None
        else MultiplicitySpec(correction=correction, q=q)
    )
    return AnalysisPlan(view_multiplicity=spec, **fields)


REVENUE = MetricSpec(name="revenue", type="mean")
CONVERTED = MetricSpec(name="converted", type="conversion")
PER_SESSION = MetricSpec(
    name="orders_per_session", type="ratio", numerator="orders", denominator="sessions"
)
THREE = [REVENUE, CONVERTED, PER_SESSION]
UNITS = units()
SIX = units(2400, seed=13, countries=("US", "GB", "DE", "FR", "IT", "ES"))
ENCOURAGED = units(3000, seed=3)
UNCORRECTED = plan("none")
CUPED = Method.cuped(covariates="pre_revenue")


def encouragement(*, one_sided: bool = False, exclusion: bool = True) -> Any:
    """An encouragement design whose uptake is the ``took_up`` column."""
    return Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="took_up"),
        one_sided=one_sided,
        exclusion_restriction=ExclusionRestriction(justification="only through uptake")
        if exclusion
        else None,
    )


def critical(level: float, reference: str = "normal", df: float | None = None) -> float:
    """The two-sided critical value a closed interval at ``level`` was cut with."""
    tail = (1.0 - level) / 2.0
    return float(student_law.isf(tail, df) if reference == "t" else normal_law.isf(tail))


def interval(
    center: float,
    se: float,
    *,
    scale: str = "relative",
    level: float = 0.95,
    alpha: float | None = None,
    reference: str = "normal",
    df: float | None = None,
    moments: bool = True,
    open_side: str | None = None,
) -> Any:
    """An ``Estimate`` cut from known working-scale moments.

    A relative estimate holds ``expm1`` of the log-scale center and bounds; an absolute one
    holds them as given. An open interval keeps one bound, cut at the full tail ``1 - level``.
    """
    back = math.expm1 if scale == "relative" else float
    fields: dict[str, Any] = {"value": back(center), "level": level}
    if open_side is None:
        z = critical(level, reference, df)
        fields |= {"lb": back(center - z * se), "ub": back(center + z * se)}
        if alpha is not None:
            fields["alpha"] = alpha
    else:
        tail = math.fsum((1.0, -level)) if alpha is None else alpha
        z = float(normal_law.isf(tail))
        fields |= {"open_side": open_side, "alpha": tail}
        fields |= (
            {"ub": back(center + z * se)} if open_side == "lower" else {"lb": back(center - z * se)}
        )
    if moments:
        fields |= {"log_mean": center, "log_se": se}
    return Estimate(**fields)


def segment_row(segment: str, lift: Any, **fields: Any) -> Any:
    """One segment row of a breakout by country, as a saved row is rebuilt."""
    identity = {
        "metric": "revenue",
        "group_id": "treatment",
        "method": "unadjusted",
        "method_role": "decision",
        "dimension": "country",
        "dimension_value": segment,
        "lift": lift,
    }
    return BreakoutEstimate(**(identity | fields))


def relative_rows(
    moments: Mapping[str, tuple[float, float]], *, lift_options: Any = None, **fields: Any
) -> Any:
    """Relative segment rows from ``{segment: (log-scale mean, standard error)}``."""
    return BreakoutEstimates(
        [
            segment_row(name, interval(mean, se, **dict(lift_options or {})), **fields)
            for name, (mean, se) in moments.items()
        ]
    )


def absolute_rows(
    moments: Mapping[str, tuple[float, float]],
    *,
    estimand: str = "late",
    lift_options: Any = None,
    **fields: Any,
) -> Any:
    """Absolute segment rows from ``{segment: (additive mean, standard error)}``."""
    options = {"scale": "absolute", **dict(lift_options or {})}
    return BreakoutEstimates(
        [
            segment_row(
                name,
                interval(mean, se, **options),
                estimand=estimand,
                value_scale="absolute",
                **fields,
            )
            for name, (mean, se) in moments.items()
        ]
    )


FIVE_MOMENTS = {
    "US": (0.20, 0.05),
    "GB": (0.10, 0.04),
    "DE": (-0.02, 0.06),
    "FR": (0.05, 0.03),
    "IT": (0.12, 0.08),
}
TWO_MOMENTS = {"US": (0.20, 0.05), "GB": (0.10, 0.04)}


def first(moments: Mapping[str, Any], count: int) -> dict[str, Any]:
    """The first ``count`` segments of a moments mapping."""
    return dict(list(moments.items())[:count])


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/heterogeneity-and-rollout.md
# --------------------------------------------------------------------------------------


def guide_frame() -> pl.DataFrame:
    """The guide's first example frame, as written."""
    rng = np.random.default_rng(21)
    n = 4000
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    segment = rng.choice(["us", "eu", "apac"], size=n)
    seg_lift = {"us": 0.10, "eu": 0.02, "apac": -0.01}
    base = 20.0
    revenue = (
        base
        + np.array([seg_lift[s] for s in segment]) * base * (variant == "treatment")
        + rng.normal(0, 6, n)
    )
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": variant,
            "segment": segment,
            "revenue": revenue,
        }
    )


def guide_binding() -> tuple[Any, Any]:
    return from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="revenue", type="mean")],
        breakouts=["segment"],
    )


def guide_rows() -> Any:
    experiment, reader = guide_binding()
    breakout_view = View.breakout(())
    return run(experiment.with_views(breakout_view), reader, views=(breakout_view,)).readout(
        breakout_view
    )


@call("doc.heterogeneity_example", "guide: segment_heterogeneity on one breakout readout")
def _doc_heterogeneity_example() -> Any:
    breakout_estimates = guide_rows()
    summary, segments = segment_heterogeneity(breakout_estimates)
    return {
        "input": consumed(breakout_estimates),
        "printed": [
            [row.metric, row.dimension, row.scale, row.q, row.tau2, row.i2] for row in summary
        ],
        "summary": list(summary),
        "segments": list(segments),
        "result_type": type(segment_heterogeneity(breakout_estimates)).__name__,
        "collections": [type(summary).__name__, type(segments).__name__],
    }


@call("doc.rollout_example", "guide: segment_rollout_recommendation at the default zero cost")
def _doc_rollout_example() -> Any:
    breakout_estimates = guide_rows()
    recommendations, rollout_segments = segment_rollout_recommendation(breakout_estimates)
    return {
        "printed": [[row.metric, row.dimension] for row in recommendations]
        + [[row.dimension_value, row.selected, row.excluded] for row in rollout_segments],
        "recommendations": list(recommendations),
        "segments": list(rollout_segments),
        "collections": [type(recommendations).__name__, type(rollout_segments).__name__],
    }


@call("doc.contrast_two_segments", "guide data: segment_contrast on each pair of segments")
def _doc_contrast_two_segments() -> Any:
    rows = guide_rows()
    return {
        f"{a}-{b}": attempt(lambda a=a, b=b: segment_contrast(rows, a, b))
        for a, b in (("us", "eu"), ("eu", "us"), ("us", "apac"), ("eu", "apac"))
    }


DECLARED = """\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: purchase, column: revenue}
      - {name: refund, column: revenue}
metrics:
  - {name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum,
     window_days: 1, preferred_direction: increase, rollout_cost: 0.02}
  - {name: refunds, type: mean, entity: user_id, fact: refund, aggregation: sum,
     window_days: 1, preferred_direction: decrease}
  - {name: undirected, type: mean, entity: user_id, fact: purchase, aggregation: sum,
     window_days: 1}
"""


def declared_metrics(text: str = DECLARED) -> dict[str, Any]:
    """Warehouse ``Metric`` declarations by name, loaded from definitions text."""
    with TemporaryDirectory() as directory:
        Path(directory, "metrics.yaml").write_text(text, encoding="utf-8")
        return {metric.name: metric for metric in load_definitions(directory).metrics}


@call(
    "doc.cost_precedence",
    "guide: explicit rollout_cost, then a Metric's declared cost, then zero",
)
def _doc_cost_precedence() -> Any:
    from increment.workflows import metrics

    experiment, reader = guide_binding()
    view = View.breakout(())
    with reader:
        rows = run(experiment.with_views(view), reader, views=(view,)).readout(view)
        frame_metrics = metrics(experiment, reader)
    declared = declared_metrics()["revenue"]
    return answers(
        rows,
        show_input=False,
        rollout_options={
            "zero": {},
            "frame_metrics_declare_none": {"metrics": frame_metrics},
            "declared": {"metrics": [declared]},
            "explicit_number_over_declared": {"metrics": [declared], "rollout_cost": 0.05},
            "explicit_mapping_over_declared": {
                "metrics": [declared],
                "rollout_cost": {"revenue": 0.05},
            },
            "explicit_integer": {"rollout_cost": 0},
            "mapping_of_other_known_metric": {
                "metrics": [declared_metrics()["undirected"]],
                "rollout_cost": {"undirected": 0.5},
            },
            "mapping_unknown_name": {"rollout_cost": {"revenu": 0.05}},
            "empty_mapping": {"rollout_cost": {}},
        },
    ) | {
        "frame_metrics": [
            [metric.name, getattr(metric, "rollout_cost", "<no field>")] for metric in frame_metrics
        ],
        "declared_cost": declared.rollout_cost,
    }


@call(
    "doc.direction_not_increase",
    "guide: a decrease, neutral or inconsistent direction refuses pricing, with or without metrics=",
)
def _doc_direction_not_increase() -> Any:
    declared = declared_metrics()
    out: dict[str, Any] = {}
    for direction in ("increase", "decrease", "neutral", None):
        metric = MetricSpec(name="revenue", type="mean", preferred_direction=direction)
        rows = segment_rows(table(UNITS), metrics=[metric], plan=UNCORRECTED)
        out[f"rows_{direction}"] = {
            "row_directions": sorted({str(row.preferred_direction) for row in rows}),
            "without_metrics": attempt(lambda rows=rows: rollout(rows)),
            "declared_increase": attempt(
                lambda rows=rows: rollout(rows, metrics=[declared["revenue"]])
            ),
            "heterogeneity_summary": attempt(lambda rows=rows: heterogeneity(rows)["summary"]),
        }
    rows = segment_rows(table(UNITS), metrics=[REVENUE], plan=UNCORRECTED)
    renamed = {
        name: metric.model_copy(update={"name": "revenue"}) for name, metric in declared.items()
    }
    out["declared_decrease_on_undirected_rows"] = attempt(
        lambda: rollout(rows, metrics=[renamed["refunds"]])
    )
    out["declared_undirected"] = attempt(lambda: rollout(rows, metrics=[renamed["undirected"]]))
    out["declared_both_directions"] = attempt(
        lambda: rollout(rows, metrics=[declared["revenue"], renamed["refunds"]])
    )
    out["declared_decrease_for_absent_metric"] = attempt(
        lambda: rollout(rows, metrics=[declared["refunds"]])
    )
    try:
        declared_metrics(DECLARED.replace("preferred_direction: increase, ", ""))
        out["cost_without_increase_at_load"] = "accepted"
    except Exception as error:
        refusal = raised(error)
        refusal.pop("context", None)  # it names the temporary directory
        out["cost_without_increase_at_load"] = {"$raised": refusal}
    return out


@call(
    "doc.absolute_families_not_priced",
    "guide: encouragement rows; only relative families are priced, absolute ones pool additively",
)
def _doc_absolute_families_not_priced() -> Any:
    metric = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
    rows = segment_rows(
        table(ENCOURAGED), metrics=[metric], control=None, design=encouragement(), plan=UNCORRECTED
    )
    out = answers(
        rows,
        pairs={
            "itt": pair(rows, "US", "DE", estimand="itt"),
            "compliance_relative": pair(
                rows, "US", "DE", estimand="compliance", value_scale="relative"
            ),
            "late_absolute": pair(rows, "US", "DE", estimand="late", value_scale="absolute"),
            "late_relative": pair(rows, "US", "DE", estimand="late", value_scale="relative"),
            "late_absolute_alpha_0.1": pair(
                rows, "US", "DE", 0.1, estimand="late", value_scale="absolute"
            ),
            "unscoped": pair(rows, "US", "DE"),
        },
    )
    only_absolute = scoped(rows, value_scale="absolute")
    out["rollout:absolute_rows_only"] = attempt(lambda: rollout(only_absolute))
    out["heterogeneity:absolute_rows_only"] = attempt(lambda: heterogeneity(only_absolute))
    return out


@call(
    "doc.unresolved_posterior",
    "guide: a tau posterior that cannot be integrated withholds shrunken rows; rollout raises",
)
def _doc_unresolved_posterior() -> Any:
    names = ("US", "GB", "DE")
    errors = [math.sqrt(v) for v in HARD_VAR]
    absolute = absolute_rows(dict(zip(names, zip(HARD_EST, errors, strict=True), strict=True)))
    small = 1e-6
    scaled = {
        name: (e * small, s * small) for name, e, s in zip(names, HARD_EST, errors, strict=True)
    }
    narrow = {"tau_prior_scale": 0.2573 * small}
    options = {"default": {}, "narrow_prior": narrow}
    beyond = {"US": (0.5, 1e-152), "GB": (-0.5, 1e-152), "DE": (0.0, 1e-152)}
    overflow = absolute_rows({"US": (1e200, 1e-5), "GB": (-1e200, 1e-5), "DE": (0.0, 1e-5)})
    return {
        "absolute_additive_units": answers(
            absolute, show_input=False, heterogeneity_options=ALPHAS
        ),
        "absolute_itt": answers(
            absolute_rows(
                dict(zip(names, zip(HARD_EST, errors, strict=True), strict=True)), estimand="itt"
            ),
            show_input=False,
        ),
        "relative": answers(
            relative_rows(scaled, abs_diff=1.0, abs_se=0.5),
            show_input=False,
            heterogeneity_options=options,
            rollout_options=options,
        ),
        "relative_spread_beyond_range": answers(relative_rows(beyond), show_input=False),
        "relative_error_squared_underflows": answers(
            relative_rows({"US": (300.0, 1e-200), "GB": (-300.0, 1e-200), "DE": (0.0, 1e-200)}),
            show_input=False,
        ),
        "absolute_q_overflows": answers(overflow, show_input=False),
    }


# --------------------------------------------------------------------------------------
# Metric kinds, corrections, hypotheses, methods, arms and segment columns
# --------------------------------------------------------------------------------------

ALPHAS = {"default": {}, "alpha_0.1": {"alpha": 0.1}, "alpha_0.01": {"alpha": 0.01}}
REBUILDS = {
    "matching": {},
    "alpha_0.1": {"alpha": 0.1},
    "alpha_within_match_tolerance": {"alpha": 0.05 * (1 + 5e-10)},
    "alpha_outside_match_tolerance": {"alpha": 0.05 * (1 + 2e-9)},
}


def each_pair(rows: Any, alpha: float | None = None, **scope: Any) -> dict[str, Any]:
    """Thunks contrasting the three default countries pairwise within one grouping."""
    return {
        f"{a}-{b}": pair(rows, a, b, alpha, **scope)
        for a, b in (("US", "GB"), ("US", "DE"), ("GB", "DE"))
    }


for _name, _metric in (("mean", REVENUE), ("conversion_sparse", CONVERTED), ("ratio", PER_SESSION)):
    for _correction in ("bh", "bonferroni", "none"):

        @call(
            f"kind.{_name}_{_correction}",
            f"{_name} metric under {_correction}: heterogeneity at three alphas, rollout, contrasts",
        )
        def _kind(metric: Any = _metric, correction: str = _correction) -> Any:
            rows = segment_rows(table(UNITS), metrics=[metric], plan=plan(correction))
            return answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))


@call("kind.three_kinds_default_plan", "mean, conversion and ratio in one default BH family")
def _kind_three_kinds() -> Any:
    rows = segment_rows(table(UNITS), metrics=THREE)
    return answers(
        rows,
        pairs={
            "revenue": pair(rows, "US", "GB", metric="revenue"),
            "ratio": pair(rows, "US", "GB", metric="orders_per_session"),
            "all_metrics_unscoped": pair(rows, "US", "GB"),
        },
    )


@call(
    "kind.conversion_dense",
    "a conversion with dense counts takes the delta route: Normal-theory rows by segment",
)
def _kind_conversion_dense() -> Any:
    out = {}
    for correction in ("bh", "none"):
        rows = segment_rows(table(dense_conversions()), metrics=[CONVERTED], plan=plan(correction))
        out[correction] = answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))
    return out


@call(
    "kind.conversion_finite_sample",
    "a conversion pinned to finite-sample inference: exact rows are pooled, never contrasted",
)
def _kind_conversion_finite_sample() -> Any:
    metric = MetricSpec(
        name="converted",
        type="conversion",
        decision_method=Method.unadjusted(conversion_inference="finite_sample"),
    )
    out = {}
    for name, columns in (("sparse", UNITS), ("dense", dense_conversions(30000, seed=8))):
        rows = segment_rows(table(columns), metrics=[metric], plan=UNCORRECTED)
        out[name] = answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))
    return out


@call(
    "kind.retention_panel",
    "a retention metric by segment from a one-row-per-unit-per-day panel",
)
def _kind_retention_panel() -> Any:
    rng = np.random.default_rng(17)
    rows = []
    for i in range(900):
        arm = ("control", "treatment")[int(rng.integers(0, 2))]
        country = COUNTRIES[int(rng.integers(0, 3))]
        stay = 0.35 * (1 + (LIFT[country] if arm == "treatment" else 0.0))
        for day in range(4):
            rows.append(
                {
                    "unit": f"u{i:04d}",
                    "arm": arm,
                    "country": country,
                    "day": dt.date(2025, 1, 1) + dt.timedelta(days=day),
                    "enrolled": dt.date(2025, 1, 1),
                    "active": int(day == 0 or rng.random() < stay),
                }
            )
    metric = MetricSpec(name="active", type="retention", threshold_days=(1, 3))
    return read(
        pl.DataFrame(rows),
        shape="panel",
        date="day",
        exposure_date="enrolled",
        metrics=[metric],
        plan=UNCORRECTED,
        answer={"pairs": {}},
    )


for _side in ("greater", "less"):

    @call(
        f"hypothesis.{_side}",
        f"one-sided alternative='{_side}': open rows; a rebuild at another alpha is refused",
    )
    def _hypothesis_one_sided(side: str = _side) -> Any:
        out = {}
        for correction in ("bh", "bonferroni", "none"):
            rows = segment_rows(
                table(UNITS),
                metrics=[REVENUE, CONVERTED],
                plan=plan(correction, alternative=side),
            )
            out[correction] = answers(
                rows,
                heterogeneity_options=ALPHAS,
                pairs={
                    "revenue": pair(rows, "US", "GB", metric="revenue"),
                    "revenue_alpha_0.5": pair(rows, "US", "GB", 0.5, metric="revenue"),
                    "converted": pair(rows, "US", "GB", metric="converted"),
                },
            )
        return out


@call(
    "hypothesis.roles_and_margins",
    "primary, secondary and guardrails with margins: the answers ignore role and null",
)
def _hypothesis_roles_and_margins() -> Any:
    from increment import ExperimentMetric

    metrics = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
        MetricSpec(
            name="orders_per_session",
            type="ratio",
            numerator="orders",
            denominator="sessions",
            preferred_direction="increase",
        ),
    ]
    return read(
        table(UNITS),
        metrics=metrics,
        plan=AnalysisPlan(
            primary="revenue",
            secondaries=("converted",),
            guardrails=(ExperimentMetric(metric="orders_per_session", margin=0.05),),
        ),
        answer={"pairs": {}},
    )


@call("hypothesis.plan_alpha", "plan alpha 0.01 and 0.2: stored levels against the default 0.05")
def _hypothesis_plan_alpha() -> Any:
    out = {}
    for alpha in (0.01, 0.2):
        for correction in ("bh", "none"):
            rows = segment_rows(table(UNITS), metrics=[REVENUE], plan=plan(correction, alpha=alpha))
            out[f"{alpha}:{correction}"] = answers(
                rows,
                heterogeneity_options={"default": {}, "matching": {"alpha": alpha}},
                pairs={
                    "default": pair(rows, "US", "GB"),
                    "matching": pair(rows, "US", "GB", alpha),
                },
            )
    return out


@call("method.cuped_decision", "scalar CUPED as the decision method")
def _method_cuped_decision() -> Any:
    metric = MetricSpec(name="revenue", type="mean", decision_method=CUPED)
    out = {}
    for correction in ("bh", "none"):
        rows = segment_rows(table(UNITS), metrics=[metric], plan=plan(correction))
        out[correction] = answers(rows, pairs=each_pair(rows))
    return out


@call(
    "method.cuped_sensitivity",
    "an unadjusted decision row beside a CUPED sensitivity row: one grouping per method",
)
def _method_cuped_sensitivity() -> Any:
    metric = MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))
    rows = segment_rows(table(UNITS), metrics=[metric], plan=UNCORRECTED)
    return answers(
        rows,
        pairs={
            "unadjusted": pair(rows, "US", "GB", method="unadjusted"),
            "cuped": pair(rows, "US", "GB", method="cuped"),
            "both_methods_unscoped": pair(rows, "US", "GB"),
        },
    )


@call("method.cuped_multicovariate", "several-covariate CUPED by segment")
def _method_cuped_multicovariate() -> Any:
    method = Method.cuped_multicovariate(covariates=["pre_revenue", "sessions"])
    metric = MetricSpec(name="revenue", type="mean", decision_method=method)
    rows = segment_rows(table(UNITS), metrics=[metric], plan=UNCORRECTED)
    return answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))


@call("method.cuped_ratio_and_conversion", "scalar CUPED on a ratio and on a conversion")
def _method_cuped_ratio_and_conversion() -> Any:
    metrics = [
        MetricSpec(
            name="orders_per_session",
            type="ratio",
            numerator="orders",
            denominator="sessions",
            decision_method=CUPED,
        ),
        MetricSpec(name="converted", type="conversion", decision_method=CUPED),
    ]
    rows = segment_rows(table(UNITS), metrics=metrics, plan=UNCORRECTED)
    return answers(
        rows,
        pairs={
            "ratio": pair(rows, "US", "GB", metric="orders_per_session"),
            "conversion": pair(rows, "US", "GB", metric="converted"),
        },
    )


@call("method.winsorized", "fixed and percentile winsor caps by segment")
def _method_winsorized() -> Any:
    out = {}
    for name, caps in (
        ("fixed", Winsorization(lower_value=12.0, upper_value=36.0)),
        ("percentile", Winsorization(upper_percentile=0.95)),
    ):
        metric = MetricSpec(name="revenue", type="mean", winsorization=caps)
        out[name] = read(
            table(UNITS), metrics=[metric], plan=UNCORRECTED, answer={"show_input": name == "fixed"}
        )
    return out


@call(
    "method.prior",
    "an informative prior: pooling and contrasts use the sampling moments, not the posterior",
)
def _method_prior() -> Any:
    out = {}
    for name, prior in (
        ("normal", Normal(mu=0.0, sigma=0.05)),
        ("relative", RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.05))),
    ):
        try:
            rows = segment_rows(
                table(UNITS),
                metrics=[MetricSpec(name="revenue", type="mean", prior=prior)],
                plan=UNCORRECTED,
            )
        except Exception as error:
            out[name] = {"run": {"$raised": raised(error)}}
            continue
        out[name] = answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))
    return out


@call("arms.three_arms", "two treatment arms: one grouping per arm in every answer")
def _arms_three_arms() -> Any:
    columns = units(1800, seed=11, arms=("control", "treatment", "variant_b"))
    out = {}
    for correction in ("bh", "none"):
        rows = segment_rows(table(columns), metrics=[REVENUE, CONVERTED], plan=plan(correction))
        out[correction] = answers(
            rows,
            pairs={
                "treatment": pair(rows, "US", "GB", metric="revenue", group_id="treatment"),
                "variant_b": pair(rows, "US", "GB", metric="revenue", group_id="variant_b"),
                "both_arms_unscoped": pair(rows, "US", "GB", metric="revenue"),
            },
        )
    return out


@call("dimension.two_columns", "two breakout columns: one grouping per column, k of 3 and 2")
def _dimension_two_columns() -> Any:
    rows = segment_rows(
        table(UNITS), metrics=[REVENUE], breakouts=["country", "device"], plan=UNCORRECTED
    )
    return answers(
        rows,
        pairs={
            "country": pair(rows, "US", "GB", dimension="country"),
            "device": pair(rows, "mobile", "desktop", dimension="device"),
            "across_columns": pair(rows, "US", "mobile"),
        },
    )


@call("dimension.labels", "segment labels: booleans, integers, a missing label and odd strings")
def _dimension_labels() -> Any:
    count = len(UNITS["unit"])
    columns = {
        "boolean": [i % 2 == 0 for i in range(count)],
        "integer": [i % 3 for i in range(count)],
        "with_null": [None if i % 4 == 0 else ("a", "b")[i % 2] for i in range(count)],
        "strings": [("True", "true", " spaced ", "ünï")[i % 4] for i in range(count)],
    }
    pairs = {
        "boolean": ("true", "false"),
        "integer": ("0", "2"),
        "with_null": ("a", "__null__"),
        "strings": ("True", "true"),
    }
    out = {}
    for name, values in columns.items():
        try:
            rows = segment_rows(
                table({**UNITS, "label": values}),
                metrics=[REVENUE],
                breakouts=["label"],
                plan=UNCORRECTED,
            )
        except Exception as error:
            out[name] = {"run": {"$raised": raised(error)}}
            continue
        out[name] = answers(rows, pairs={"pair": pair(rows, *pairs[name])})
    return out


@call(
    "dimension.segment_count",
    "2, 3, 4, 5 and 6 segments: I-squared needs five, its bounds three",
)
def _dimension_segment_count() -> Any:
    out = {}
    for count in (2, 3, 4, 5, 6):
        chosen = set(("US", "GB", "DE", "FR", "IT", "ES")[:count])
        rows_kept = [i for i, c in enumerate(SIX["country"]) if c in chosen]
        rows = segment_rows(
            table(keep(SIX, rows_kept)), metrics=[REVENUE, CONVERTED], plan=UNCORRECTED
        )
        out[str(count)] = answers(rows, show_input=count == 6)
    return out


# --------------------------------------------------------------------------------------
# Encouragement, populations and sequential rows
# --------------------------------------------------------------------------------------


@call(
    "design.encouragement",
    "encouragement: ITT, compliance and LATE families of a mean and a conversion, at three alphas",
)
def _design_encouragement() -> Any:
    out: dict[str, Any] = {}
    for correction in (None, "bh", "bonferroni", "none"):
        try:
            rows = segment_rows(
                table(ENCOURAGED),
                metrics=[
                    MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
                    MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
                ],
                control=None,
                design=encouragement(),
                plan=plan(correction),
            )
        except Exception as error:
            out[str(correction)] = {"run": {"$raised": raised(error)}}
            continue
        out[str(correction)] = answers(
            rows,
            heterogeneity_options=ALPHAS,
            pairs={
                f"{metric}:{estimand}:{scale}": pair(
                    rows, "US", "GB", metric=metric, estimand=estimand, value_scale=scale
                )
                for metric in ("revenue", "converted")
                for estimand, scale in (
                    ("itt", "relative"),
                    ("compliance", "relative"),
                    ("compliance", "absolute"),
                    ("late", "absolute"),
                    ("late", "relative"),
                )
            },
        )
    return out


@call(
    "design.encouragement_variants",
    "encouragement: one-sided uptake, and no exclusion restriction",
)
def _design_encouragement_variants() -> Any:
    metric = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
    no_control_uptake = dict(ENCOURAGED)
    no_control_uptake["took_up"] = [
        took if arm == "treatment" else 0
        for took, arm in zip(ENCOURAGED["took_up"], ENCOURAGED["arm"], strict=True)
    ]
    return {
        name: read(
            table(columns),
            metrics=[metric],
            control=None,
            design=encouragement(**options),
            plan=UNCORRECTED,
            answer={"pairs": {}},
        )
        for name, columns, options in (
            ("one_sided", no_control_uptake, {"one_sided": True}),
            ("one_sided_with_control_uptake", ENCOURAGED, {"one_sided": True}),
            ("no_exclusion", ENCOURAGED, {"exclusion": False}),
        )
    }


def relabelled(rows: Iterable[Any], **fields: Any) -> list[Any]:
    """Copies of segment rows with identity fields replaced, as a second saved result has."""
    return [row.model_copy(update=fields) for row in rows]


@call(
    "population.assigned_and_triggered",
    "rows of two analysis populations, two sources and two roles stay separate groupings",
)
def _population_assigned_and_triggered() -> Any:
    rows = list(segment_rows(table(UNITS), metrics=[REVENUE], plan=UNCORRECTED))
    out = {}
    for name, fields in (
        ("population", {"analysis_population": "triggered"}),
        ("source", {"source": "orders"}),
        ("method", {"method": "cuped", "method_role": "sensitivity"}),
        ("estimand", {"estimand": "compliance"}),
    ):
        both = BreakoutEstimates(rows + relabelled(rows, **fields))
        scope = {k: v for k, v in fields.items() if k != "method_role"}
        out[name] = answers(
            both,
            show_input=False,
            pairs={
                "relabelled": pair(both, "US", "GB", **scope),
                "unscoped": pair(both, "US", "GB"),
            },
        )
    mixed = BreakoutEstimates([rows[0], *relabelled(rows[1:], analysis_population="triggered")])
    out["one_segment_per_population"] = answers(
        mixed, show_input=False, pairs={"across_populations": pair(mixed, "DE", "GB")}
    )
    return out


def panel_units(columns: Mapping[str, Sequence[Any]], days: int = 10) -> pl.DataFrame:
    """One row per unit with an exposure day spread over ``days`` days."""
    count = len(columns["unit"])
    day = [dt.date(2025, 1, 1) + dt.timedelta(days=i % days) for i in range(count)]
    return pl.DataFrame({**columns, "day": day})


@call(
    "design.sequential_segments",
    "a registered segmented sequential breakout: heterogeneity and contrast refuse, rollout is empty",
)
def _design_sequential_segments() -> Any:
    from increment.workflows import capture_sequential

    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    out: dict[str, Any] = {}
    for kind, metric, extra in (
        ("always_valid", {"name": "converted", "type": "conversion"}, {"baseline_rate": 0.3}),
        (
            "asymptotic_mean",
            {"name": "revenue", "type": "mean"},
            {"expected_decision_sample_size": 3000},
        ),
    ):
        inference = InferenceSpec(kind=kind, segments={"country": COUNTRIES}, **extra)
        declared = AnalysisPlan(primary=metric["name"], inference=inference)
        out[f"{kind}:summary"] = read(
            panel_units(ENCOURAGED),
            exposure_date="day",
            control=None,
            design=design,
            metrics=[MetricSpec(**metric)],
            plan=declared,
        )
        try:
            experiment, reader = from_frame(
                panel_units(ENCOURAGED),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="day",
                design=design,
                metrics=[MetricSpec(window_days=1, **metric)],
                plan=declared,
                breakouts=["country"],
            )
            with reader:
                capture_sequential(experiment, reader, finalized=True, as_of=dt.date(2025, 1, 10))
                rows = run(
                    experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)
                ).readout(ALL_SEGMENTS)
                out[f"{kind}:panel"] = answers(
                    rows,
                    heterogeneity_options=ALPHAS,
                    pairs={"US-GB": pair(rows, "US", "GB")},
                )
        except Exception as error:
            out[f"{kind}:panel"] = {"run": {"$raised": raised(error)}}
    return out


# --------------------------------------------------------------------------------------
# Results with a number missing: excluded segments, unusable variances, too few segments
# --------------------------------------------------------------------------------------


def thinned() -> dict[str, list[Any]]:
    """Six countries: FR has no treated unit, IT one treated unit, ES a constant revenue."""
    columns = {
        name: list(values)
        for name, values in units(
            600, seed=9, countries=("US", "GB", "DE", "FR", "IT", "ES")
        ).items()
    }
    treated_in_italy = 0
    for i, country in enumerate(columns["country"]):
        if country == "FR":
            columns["arm"][i] = "control"
        if country == "ES":
            columns["revenue"][i] = 10.0
        if country == "IT" and columns["arm"][i] == "treatment":
            treated_in_italy += 1
            if treated_in_italy > 1:
                columns["arm"][i] = "control"
    return columns


@call(
    "missing.excluded_segments",
    "segments without a treatment arm, with one treated unit and with no variance",
)
def _missing_excluded_segments() -> Any:
    out = {}
    for correction in ("bh", "none"):
        rows = segment_rows(table(thinned()), metrics=[REVENUE, CONVERTED], plan=plan(correction))
        out[correction] = answers(
            rows,
            heterogeneity_options=ALPHAS,
            pairs={
                "live_pair": pair(rows, "US", "GB", metric="revenue"),
                "excluded_segment": pair(rows, "US", "FR", metric="revenue"),
                "few_units_segment": pair(rows, "IT", "US", metric="revenue"),
                "zero_variance_segment": pair(rows, "ES", "US", metric="revenue"),
                "absent_segment": pair(rows, "US", "XX", metric="revenue"),
            },
        )
    return out


@call(
    "missing.too_few_live_segments",
    "fewer than two usable segments: nothing is returned, nothing is refused",
)
def _missing_too_few_live_segments() -> Any:
    columns = thinned()
    one_live = [i for i, c in enumerate(columns["country"]) if c in ("US", "FR", "ES")]
    none_live = [i for i, c in enumerate(columns["country"]) if c in ("FR", "ES")]
    out = {
        "one_live": read(table(keep(columns, one_live)), metrics=[REVENUE], plan=UNCORRECTED),
        "none_live": read(table(keep(columns, none_live)), metrics=[REVENUE], plan=UNCORRECTED),
        "no_rows": answers(BreakoutEstimates([]), heterogeneity_options=ALPHAS),
        "plain_list": answers(list(guide_rows()), show_input=False),
    }
    return out


@call(
    "missing.zero_counts",
    "conversion segments with no control or no treated conversions",
)
def _missing_zero_counts() -> Any:
    columns = {name: list(values) for name, values in units(900, seed=4).items()}
    for i, (arm, country) in enumerate(zip(columns["arm"], columns["country"], strict=True)):
        if country == "GB" and arm == "control":
            columns["converted"][i] = 0
        if country == "DE" and arm == "treatment":
            columns["converted"][i] = 0
    out = {}
    for correction in ("bh", "none"):
        rows = segment_rows(table(columns), metrics=[CONVERTED], plan=plan(correction))
        out[correction] = answers(rows, heterogeneity_options=ALPHAS, pairs=each_pair(rows))
    return out


@call(
    "missing.metric_values",
    "missing metric values under missing='zero' and 'skip'; the default refuses upstream",
)
def _missing_metric_values() -> Any:
    columns = dict(UNITS)
    columns["revenue"] = [None if i % 9 == 0 else v for i, v in enumerate(UNITS["revenue"])]
    return {
        policy: read(
            table(columns),
            metrics=[MetricSpec(name="revenue", type="mean", missing=policy)],
            plan=UNCORRECTED,
        )
        for policy in ("error", "zero", "skip")
    }


# --------------------------------------------------------------------------------------
# Options: alpha, tau_prior_scale, rollout_cost
# --------------------------------------------------------------------------------------

ALPHA_VALUES = {
    "default": {},
    "typical_0.1": {"alpha": 0.1},
    "small_0.001": {"alpha": 0.001},
    "half": {"alpha": 0.5},
    "low_end_1e-300": {"alpha": 1e-300},
    "high_end_below_one": {"alpha": math.nextafter(1.0, 0.0)},
    "smallest_float": {"alpha": 5e-324},
    "zero": {"alpha": 0.0},
    "one": {"alpha": 1.0},
    "negative": {"alpha": -0.05},
    "above_one": {"alpha": 1.5},
    "nan": {"alpha": math.nan},
    "text": {"alpha": "0.05"},
    "none": {"alpha": None},
}


@call(
    "option.alpha_heterogeneity", "segment_heterogeneity(alpha=): default, typical, ends, outside"
)
def _option_alpha_heterogeneity() -> Any:
    rows = segment_rows(table(SIX), metrics=[REVENUE], plan=UNCORRECTED)
    return answers(rows, heterogeneity_options=ALPHA_VALUES, rollout_options={})


@call("option.alpha_contrast", "segment_contrast(alpha=): default, typical, ends, outside")
def _option_alpha_contrast() -> Any:
    rows = segment_rows(table(UNITS), metrics=[REVENUE], plan=UNCORRECTED)
    out = {
        name: attempt(lambda o=options: segment_contrast(rows, "US", "GB", **o))
        for name, options in ALPHA_VALUES.items()
    }
    out["positional"] = attempt(lambda: segment_contrast(rows, "US", "GB", 0.1))
    return out


TAU_VALUES = {
    "default": {},
    "default_spelled": {"tau_prior_scale": 0.30},
    "typical_0.1": {"tau_prior_scale": 0.1},
    "wide_1.0": {"tau_prior_scale": 1.0},
    "narrow_0.001": {"tau_prior_scale": 0.001},
    "low_end_1e-300": {"tau_prior_scale": 1e-300},
    "high_end_1e300": {"tau_prior_scale": 1e300},
    "smallest_float": {"tau_prior_scale": 5e-324},
    "zero": {"tau_prior_scale": 0.0},
    "negative": {"tau_prior_scale": -0.3},
    "nan": {"tau_prior_scale": math.nan},
    "infinite": {"tau_prior_scale": math.inf},
    "text": {"tau_prior_scale": "0.3"},
    "integer": {"tau_prior_scale": 1},
}


@call(
    "option.tau_prior_scale",
    "tau_prior_scale on heterogeneity and rollout: default, typical, ends, outside",
)
def _option_tau_prior_scale() -> Any:
    rows = segment_rows(table(SIX), metrics=[REVENUE], plan=UNCORRECTED)
    return answers(rows, heterogeneity_options=TAU_VALUES, rollout_options=TAU_VALUES)


@call(
    "option.tau_prior_scale_unreached",
    "an invalid tau_prior_scale where no grouping reaches the shrinkage step",
)
def _option_tau_prior_scale_unreached() -> Any:
    one = relative_rows(first(FIVE_MOMENTS, 1))
    bad = {
        k: v for k, v in TAU_VALUES.items() if k in ("zero", "negative", "nan", "infinite", "text")
    }
    return {
        "one_segment": answers(
            one, show_input=False, heterogeneity_options=bad, rollout_options=bad
        ),
        "no_rows": answers(
            BreakoutEstimates([]), show_input=False, heterogeneity_options=bad, rollout_options=bad
        ),
    }


COST_VALUES = {
    "default": {},
    "zero": {"rollout_cost": 0.0},
    "typical_0.02": {"rollout_cost": 0.02},
    "between_segments_0.1": {"rollout_cost": 0.1},
    "above_every_segment_0.5": {"rollout_cost": 0.5},
    "far_above_5": {"rollout_cost": 5.0},
    "negative_-0.2": {"rollout_cost": -0.2},
    "low_end_above_minus_one": {"rollout_cost": math.nextafter(-1.0, 0.0)},
    "minus_one": {"rollout_cost": -1.0},
    "below_minus_one": {"rollout_cost": -1.5},
    "high_end_1e300": {"rollout_cost": 1e300},
    "infinite": {"rollout_cost": math.inf},
    "nan": {"rollout_cost": math.nan},
    "true": {"rollout_cost": True},
    "text": {"rollout_cost": "0.02"},
    "mapping": {"rollout_cost": {"revenue": 0.1}},
    "mapping_nan": {"rollout_cost": {"revenue": math.nan}},
    "mapping_minus_one": {"rollout_cost": {"revenue": -1.0}},
}


@call(
    "option.rollout_cost",
    "rollout_cost: default, typical, each side of the segments, ends of the domain, outside",
)
def _option_rollout_cost() -> Any:
    rows = segment_rows(table(SIX), metrics=[REVENUE], plan=UNCORRECTED)
    return answers(rows, heterogeneity_options={}, rollout_options=COST_VALUES)


@call(
    "option.rollout_cost_two_metrics",
    "a cost mapping naming one of two metrics; a number applies to both",
)
def _option_rollout_cost_two_metrics() -> Any:
    rows = segment_rows(table(SIX), metrics=[REVENUE, PER_SESSION], plan=UNCORRECTED)
    return answers(
        rows,
        show_input=False,
        heterogeneity_options={},
        rollout_options={
            "one_named": {"rollout_cost": {"revenue": 0.1}},
            "both_named": {"rollout_cost": {"revenue": 0.1, "orders_per_session": 0.3}},
            "number": {"rollout_cost": 0.1},
            "one_known_one_unknown": {"rollout_cost": {"revenue": 0.1, "absent": 0.1}},
            "bad_cost_for_one": {"rollout_cost": {"revenue": 0.1, "orders_per_session": -2.0}},
        },
    )


@call("option.argument_types", "wrong argument types on the three public functions")
def _option_argument_types() -> Any:
    rows = segment_rows(table(UNITS), metrics=[REVENUE], plan=UNCORRECTED)
    frame = rows.to_frame(backend="polars")
    out: dict[str, Any] = {}
    for name, value in (
        ("none", None),
        ("frame", frame),
        ("dicts", [row.model_dump() for row in rows]),
        ("text", "rows"),
        ("number", 3),
    ):
        out[f"heterogeneity:{name}"] = attempt(lambda v=value: heterogeneity(v))
        out[f"rollout:{name}"] = attempt(lambda v=value: rollout(v))
        out[f"contrast:{name}"] = attempt(lambda v=value: segment_contrast(v, "US", "GB"))
    out["contrast:labels_not_text"] = attempt(lambda: segment_contrast(rows, 1, 2))
    out["contrast:same_label_twice"] = attempt(lambda: segment_contrast(rows, "US", "US"))
    out["rollout:metrics_not_metrics"] = attempt(lambda: rollout(rows, metrics=["revenue"]))
    out["rollout:metrics_specs"] = attempt(lambda: rollout(rows, metrics=[REVENUE]))
    out["rollout:positional_metrics"] = attempt(
        lambda: segment_rollout_recommendation(rows, [REVENUE])
    )
    out["heterogeneity:unknown_keyword"] = attempt(lambda: heterogeneity(rows, level=0.9))
    return out


# --------------------------------------------------------------------------------------
# Dataframe libraries, in and out
# --------------------------------------------------------------------------------------


@call("frames.input_backends", "the same units as polars, pandas and pyarrow tables")
def _frames_input_backends() -> Any:
    return {
        backend: read(
            table(UNITS, backend),
            metrics=[REVENUE, CONVERTED],
            plan=UNCORRECTED,
            answer={"show_input": backend == "polars"},
        )
        for backend in ("polars", "pandas", "pyarrow")
    }


def frames_of(collection: Any) -> dict[str, Any]:
    """A result collection as each dataframe library, and its default."""
    out = {
        backend: attempt(lambda b=backend: collection.to_frame(backend=b))
        for backend in ("polars", "pandas", "pyarrow")
    }
    out["default_type"] = attempt(lambda: type(collection.to_frame()).__module__.split(".")[0])
    out["unknown_backend"] = attempt(lambda: collection.to_frame(backend="spark"))
    return out


@call("frames.output_backends", "to_frame of the four result collections in each library")
def _frames_output_backends() -> Any:
    rows = segment_rows(table(thinned()), metrics=[REVENUE, CONVERTED], plan=UNCORRECTED)
    summary, segments = segment_heterogeneity(rows)
    recommendations, rollout_segments = segment_rollout_recommendation(rows)
    return {
        "summary": frames_of(summary),
        "segments": frames_of(segments),
        "recommendations": frames_of(recommendations),
        "rollout_segments": frames_of(rollout_segments),
    }


@call("frames.empty_collections", "to_frame of each empty result collection keeps its columns")
def _frames_empty_collections() -> Any:
    summary, segments = segment_heterogeneity(BreakoutEstimates([]))
    recommendations, rollout_segments = segment_rollout_recommendation(BreakoutEstimates([]))
    return {
        "summary": frames_of(summary),
        "segments": frames_of(segments),
        "recommendations": frames_of(recommendations),
        "rollout_segments": frames_of(rollout_segments),
        "built_directly": {
            cls.__name__: attempt(lambda cls=cls: cls([]).to_frame(backend="polars"))
            for cls in (
                HeterogeneitySummaries,
                SegmentEstimates,
                RolloutRecommendations,
                RolloutSegments,
            )
        },
    }


@call(
    "render.summary_repr",
    "the summary row's own repr names its scale and why I-squared is withheld",
)
def _render_summary_repr() -> Any:
    live = segment_heterogeneity(relative_rows(FIVE_MOMENTS, source="orders")).summary
    few = segment_heterogeneity(relative_rows(TWO_MOMENTS)).summary
    return {"five": [repr(row) for row in live], "two": [repr(row) for row in few]}


# --------------------------------------------------------------------------------------
# Each public way data comes in: the same units through every reader
# --------------------------------------------------------------------------------------

DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {{name: page_view, column: null}}
      - {{name: purchase, column: revenue}}
      - {{name: surface, column: null}}
    properties:
      - {{name: country, column: country, dtype: string, as_of: static}}
exposures:
  - {{name: enrolled, fact: page_view}}
{triggers}metrics:
  - {{name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum,
     window_days: 1, preferred_direction: increase, rollout_cost: 0.02}}
  - {{name: ordered, type: conversion, entity: user_id, fact: purchase, window_days: 1}}
experiments:
  - name: demo
    exposure: enrolled
{trigger}    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {{secondaries: [revenue, ordered]}}
    breakouts:
      - {{property: country}}
"""
EVENT_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("group_id", pa.string()),
        ("experiment_id", pa.string()),
        ("country", pa.string()),
        ("ts", pa.timestamp("us")),
        ("event", pa.string()),
        ("revenue", pa.int64()),
    ]
)
INGRESS_METRICS = [
    MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
    MetricSpec(name="ordered", type="conversion"),
]
INGRESS_PLAN = AnalysisPlan(secondaries=("revenue", "ordered"))


def people(n: int = 900, seed: int = 4) -> list[dict[str, Any]]:
    """Seeded units with whole-number revenue, so every reader sums the same values exactly."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        arm = "treatment" if rng.random() < 0.5 else "control"
        country = COUNTRIES[int(rng.integers(0, 3))]
        shift = {"US": 6, "GB": 0, "DE": -2}[country] if arm == "treatment" else 0
        amount = int(40 + rng.integers(0, 30) + shift)
        ordered = int(rng.random() < 0.6)
        out.append(
            {
                "user_id": f"u{i:04d}",
                "variant": arm,
                "country": country,
                "revenue": amount * ordered,
                "ordered": ordered,
                "saw_surface": int(rng.random() < 0.7),
            }
        )
    return out


def events(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """The warehouse events of ``people``: an exposure, a trigger and a purchase per unit."""
    noon = dt.datetime(2025, 1, 1, 12, 0)
    out = []
    for row in rows:
        base = {
            "user_id": row["user_id"],
            "group_id": row["variant"],
            "experiment_id": "demo",
            "country": row["country"],
        }
        out.append({**base, "ts": noon, "event": "page_view", "revenue": None})
        if row["saw_surface"]:
            out.append(
                {**base, "ts": noon + dt.timedelta(seconds=30), "event": "surface", "revenue": None}
            )
        if row["ordered"]:
            out.append(
                {
                    **base,
                    "ts": noon + dt.timedelta(minutes=1),
                    "event": "purchase",
                    "revenue": row["revenue"],
                }
            )
    return pa.Table.from_pylist(out, schema=EVENT_SCHEMA)


def warehouse(rows: Sequence[Mapping[str, Any]], directory: str, *, trigger: bool = False) -> Any:
    """An in-memory DuckDB database holding the events, and definitions written beside it."""
    con = ibis.duckdb.connect(threads=1)
    con.create_table("demo_events", events(rows))
    text = DEFINITIONS.format(
        triggers="  - {name: saw_surface, fact: surface}\n" if trigger else "",
        trigger="    trigger: saw_surface\n" if trigger else "",
    )
    Path(directory, "demo.yaml").write_text(text, encoding="utf-8")
    return con


def ingress_answers(rows: Any, **more: Any) -> dict[str, Any]:
    return answers(
        rows,
        pairs={
            "revenue": pair(rows, "US", "GB", metric="revenue"),
            "ordered": pair(rows, "US", "GB", metric="ordered"),
        },
        **more,
    )


@call("ingress.unit_summary", "from_frame(shape='summary'): the shared units, one row each")
def _ingress_unit_summary() -> Any:
    try:
        rows = segment_rows(
            pl.DataFrame(people()),
            unit="user_id",
            group="variant",
            metrics=INGRESS_METRICS,
            plan=INGRESS_PLAN,
        )
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    return ingress_answers(rows)


@call("ingress.unit_panel", "from_frame(shape='panel'): the shared units, one row per unit-day")
def _ingress_unit_panel() -> Any:
    panel = pl.DataFrame([{**row, "day": dt.date(2025, 1, 1)} for row in people()])
    try:
        rows = segment_rows(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="day",
            metrics=INGRESS_METRICS,
            plan=INGRESS_PLAN,
        )
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    return ingress_answers(rows)


@call(
    "ingress.definitions",
    "from_definitions on in-memory DuckDB: the shared units; a declared rollout_cost is read",
)
def _ingress_definitions() -> Any:
    from increment.workflows import metrics

    with TemporaryDirectory() as directory:
        con = warehouse(people(), directory)
        try:
            experiment, reader = from_definitions(
                directory, con, experiment_name="demo", store="always"
            )
            with reader:
                rows = run(
                    experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)
                ).readout(ALL_SEGMENTS)
                declared = metrics(experiment, reader)
        except Exception as error:
            return {"run": {"$raised": raised(error)}}
        finally:
            con.disconnect()
    out = ingress_answers(
        rows,
        rollout_options={
            "default": {},
            "declared_metrics": {"metrics": declared},
            "explicit_over_declared": {"metrics": declared, "rollout_cost": 0.0},
        },
    )
    out["declared_costs"] = [[m.name, m.rollout_cost] for m in declared]
    return out


@call(
    "ingress.unit_day_artifact",
    "from_unit_day_artifact: the shared units, published with the segment column and adopted",
)
def _ingress_unit_day_artifact() -> Any:
    from increment.artifacts import (
        BreakoutDimensionRequest,
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
    )

    out: dict[str, Any] = {}
    with TemporaryDirectory() as directory:
        con = warehouse(people(), directory)
        try:
            experiment, reader = from_definitions(
                directory, con, experiment_name="demo", store="always"
            )
            store = WarehouseArtifactStore(con, schema_name="artifacts")
            with reader:
                context = artifact_context(experiment, reader)
                with_segments = publish_unit_day_artifact(
                    experiment,
                    reader,
                    store,
                    extensions=(
                        BreakoutDimensionRequest(
                            property_name="country", source_name="demo_events"
                        ),
                    ),
                )
                without_segments = publish_unit_day_artifact(experiment, reader, store)
            for name, reference in (("with_segments", with_segments), ("bare", without_segments)):
                try:
                    adopted, adopted_reader = from_unit_day_artifact(
                        store, reference, expected_context=context
                    )
                    with adopted_reader:
                        rows = run(
                            adopted.with_views(ALL_SEGMENTS), adopted_reader, views=(ALL_SEGMENTS,)
                        ).readout(ALL_SEGMENTS)
                    out[name] = ingress_answers(rows)
                except Exception as error:
                    out[name] = {"run": {"$raised": raised(error)}}
        except Exception as error:
            return {"publish": {"$raised": raised(error)}}
        finally:
            con.disconnect()
    return out


@call(
    "ingress.moments",
    "from_moments: exported moments hold no segment labels, so a breakout is refused",
)
def _ingress_moments() -> Any:
    import pyarrow.parquet as pq

    from increment.workflows import export_moments

    with TemporaryDirectory() as directory:
        con = warehouse(people(), directory)
        try:
            experiment, reader = from_definitions(
                directory, con, experiment_name="demo", store="always"
            )
            path = Path(directory, "moments.parquet")
            with reader:
                export_moments(experiment, reader, path)
            moment_rows = pq.read_table(path).to_pylist()
        except Exception as error:
            return {"export": {"$raised": raised(error)}}
        finally:
            con.disconnect()
    out: dict[str, Any] = {"exported_rows": len(moment_rows)}
    try:
        replay, replay_reader = from_moments(
            moment_rows, metrics=INGRESS_METRICS, control="control", plan=INGRESS_PLAN
        )
        with replay_reader:
            out["overall_rows"] = attempt(lambda: len(run(replay, replay_reader).readout()))
            out["breakout"] = attempt(
                lambda: answers(
                    run(
                        replay.with_views(ALL_SEGMENTS), replay_reader, views=(ALL_SEGMENTS,)
                    ).readout(ALL_SEGMENTS)
                )
            )
    except Exception as error:
        out["bind"] = {"$raised": raised(error)}
    return out


@call(
    "ingress.definitions_triggered",
    "from_definitions with a trigger: assigned and triggered breakouts in one result",
)
def _ingress_definitions_triggered() -> Any:
    from increment.artifacts import SourceSnapshotEvidence

    cutoff = dt.datetime(2025, 1, 31, tzinfo=dt.UTC)
    with TemporaryDirectory() as directory:
        con = warehouse(people(), directory, trigger=True)
        try:
            experiment, reader = from_definitions(
                directory,
                con,
                experiment_name="demo",
                store="always",
                source_snapshot_evidence=SourceSnapshotEvidence(cutoff, {"demo_events": cutoff}),
            )
            assigned = View.breakout(())
            triggered = View.breakout((), population="triggered")
            with reader:
                result = run(
                    experiment.with_views(assigned, triggered), reader, views=(assigned, triggered)
                )
                rows = result.readout(assigned).concat(result.readout(triggered))
        except Exception as error:
            return {"run": {"$raised": raised(error)}}
        finally:
            con.disconnect()
    return answers(
        rows,
        pairs={
            "assigned": pair(rows, "US", "GB", metric="revenue", analysis_population="assigned"),
            "triggered": pair(rows, "US", "GB", metric="revenue", analysis_population="triggered"),
            "both_populations_unscoped": pair(rows, "US", "GB", metric="revenue"),
        },
    )


# --------------------------------------------------------------------------------------
# Numeric edges and row order
# --------------------------------------------------------------------------------------


@call("edge.row_order", "the same units in reversed and shuffled row order")
def _edge_row_order() -> Any:
    count = len(UNITS["unit"])
    shuffled = [int(i) for i in np.random.default_rng(99).permutation(count)]
    return {
        name: read(
            table(keep(UNITS, order)),
            metrics=THREE,
            plan=UNCORRECTED,
            answer={"show_input": False},
        )
        for name, order in (
            ("as_given", list(range(count))),
            ("reversed", list(range(count - 1, -1, -1))),
            ("shuffled", shuffled),
        )
    }


@call("edge.segment_row_order", "the segment rows themselves reversed before each answer")
def _edge_segment_row_order() -> Any:
    rows = list(segment_rows(table(SIX), metrics=[REVENUE, CONVERTED], plan=UNCORRECTED))
    return {
        "as_given": answers(BreakoutEstimates(rows), show_input=False),
        "reversed": answers(BreakoutEstimates(rows[::-1]), show_input=False),
    }


@call("edge.large_offset", "revenue shifted by 1e9 and by 1e12: centred moments and tiny lifts")
def _edge_large_offset() -> Any:
    out = {}
    for name, offset in (("1e9", 1e9), ("1e12", 1e12)):
        columns = dict(UNITS)
        columns["revenue"] = [value + offset for value in UNITS["revenue"]]
        out[name] = read(table(columns), metrics=[REVENUE], plan=UNCORRECTED)
    return out


@call(
    "edge.neighbouring_integers",
    "integer outcomes at neighbouring values above 2**53",
)
def _edge_neighbouring_integers() -> Any:
    columns = dict(UNITS)
    base = 2**53
    columns["revenue"] = [
        base + 2 * (i % 5) + (4 if arm == "treatment" and country == "US" else 0)
        for i, (arm, country) in enumerate(zip(UNITS["arm"], UNITS["country"], strict=True))
    ]
    return read(table(columns), metrics=[REVENUE], plan=UNCORRECTED)


@call("edge.decimal_outcomes", "decimal outcomes from pyarrow and Python decimals from pandas")
def _edge_decimal_outcomes() -> Any:
    from decimal import Decimal

    values = [Decimal(str(round(v, 2))) for v in UNITS["revenue"]]
    out = {}
    for backend in ("pyarrow", "pandas", "polars"):
        columns = {**UNITS, "revenue": values}
        try:
            frame = table(columns, backend)
        except Exception as error:
            out[backend] = {"build": {"$raised": raised(error)}}
            continue
        out[backend] = read(
            frame, metrics=[REVENUE], plan=UNCORRECTED, answer={"show_input": False}
        )
    return out


@call("edge.near_overflow", "outcomes near the largest float, and tiny outcomes near underflow")
def _edge_near_overflow() -> Any:
    out = {}
    for name, factor in (
        ("1e150", 1e150),
        ("1e300", 1e300),
        ("1e-150", 1e-150),
        ("1e-300", 1e-300),
    ):
        columns = dict(UNITS)
        columns["revenue"] = [value * factor for value in UNITS["revenue"]]
        out[name] = read(
            table(columns),
            metrics=[REVENUE],
            plan=UNCORRECTED,
            answer={
                "heterogeneity_options": {"default": {}, "tau_matched": {"tau_prior_scale": factor}}
            },
        )
    return out


@call("edge.no_variance", "segments whose outcome is constant in one arm or in both")
def _edge_no_variance() -> Any:
    columns = {name: list(values) for name, values in UNITS.items()}
    for i, (arm, country) in enumerate(zip(columns["arm"], columns["country"], strict=True)):
        if country == "GB":
            columns["revenue"][i] = 20.0 if arm == "control" else 22.0
        if country == "DE" and arm == "control":
            columns["revenue"][i] = 20.0
    return read(table(columns), metrics=[REVENUE], plan=UNCORRECTED)


@call("edge.identical_segments", "segments with identical outcomes: a degenerate pooled variance")
def _edge_identical_segments() -> Any:
    block = keep(UNITS, [i for i, c in enumerate(UNITS["country"]) if c == "US"])
    columns: dict[str, list[Any]] = {name: [] for name in block}
    for country in COUNTRIES:
        for name, values in block.items():
            if name == "unit":
                columns[name] += [f"{country}-{value}" for value in values]
            elif name == "country":
                columns[name] += [country] * len(values)
            else:
                columns[name] += list(values)
    return read(table(columns), metrics=[REVENUE, CONVERTED], plan=UNCORRECTED)


@call("edge.negative_and_zero_means", "a metric with a negative, zero or sign-changing mean")
def _edge_negative_and_zero_means() -> Any:
    out = {}
    for name, shift in (("negative", -60.0), ("near_zero", -24.0)):
        columns = dict(UNITS)
        columns["revenue"] = [value + shift for value in UNITS["revenue"]]
        out[name] = read(table(columns), metrics=[REVENUE], plan=UNCORRECTED)
    return out


@call("edge.tiny_segments", "two to four units per segment and arm")
def _edge_tiny_segments() -> Any:
    seen: dict[tuple[str, str], int] = {}
    chosen = []
    for i, cell in enumerate(zip(UNITS["country"], UNITS["arm"], strict=True)):
        seen[cell] = seen.get(cell, 0) + 1
        if seen[cell] <= {"US": 2, "GB": 3, "DE": 4}[cell[0]]:
            chosen.append(i)
    return read(table(keep(UNITS, chosen)), metrics=[REVENUE, CONVERTED], plan=UNCORRECTED)


# --------------------------------------------------------------------------------------
# Saved rows: segment rows rebuilt from the public row classes
# --------------------------------------------------------------------------------------


@call(
    "state.saved_rows",
    "rows saved as JSON and read back give the same answers; edited rows are refused or differ",
)
def _state_saved_rows() -> Any:
    metric = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
    rows = segment_rows(
        table(ENCOURAGED), metrics=[metric], control=None, design=encouragement(), plan=UNCORRECTED
    )
    saved = [row.model_dump_json() for row in rows]
    restored = BreakoutEstimates([BreakoutEstimate.model_validate_json(text) for text in saved])
    again = BreakoutEstimates(
        [BreakoutEstimate.model_validate_json(row.model_dump_json()) for row in restored]
    )
    out: dict[str, Any] = {
        "step1_run": answers(rows, show_input=False),
        "step2_restored": answers(restored, show_input=False),
        "step3_restored_again": answers(again, show_input=False),
        "rows_equal": [list(rows) == list(restored), list(restored) == list(again)],
        "answers_equal": [
            segment_heterogeneity(rows) == segment_heterogeneity(restored),
            segment_rollout_recommendation(rows) == segment_rollout_recommendation(again),
        ],
    }

    def edited(change: Callable[[dict[str, Any]], None]) -> Any:
        import json

        loaded = []
        for text in saved:
            row = json.loads(text)
            change(row)
            loaded.append(BreakoutEstimate.model_validate(row))
        return BreakoutEstimates(loaded)

    def without_moments(row: dict[str, Any]) -> None:
        if row["lift"] is not None:
            row["lift"]["log_mean"] = row["lift"]["log_se"] = None

    def without_interval(row: dict[str, Any]) -> None:
        if row["lift"] is not None:
            row["lift"] |= {"lb": None, "ub": None, "level": None, "alpha": None}
            without_moments(row)

    def doubled_error(row: dict[str, Any]) -> None:
        if row["lift"] is not None and row["lift"]["log_se"] is not None:
            row["lift"]["log_se"] *= 2.0

    def as_normal(row: dict[str, Any]) -> None:
        row["reference_kind"], row["reference_df"] = "normal", None

    for name, change in (
        ("moments_removed", without_moments),
        ("interval_removed", without_interval),
        ("standard_error_doubled", doubled_error),
        ("reference_relabelled_normal", as_normal),
    ):
        try:
            changed = edited(change)
        except Exception as error:
            out[f"edited:{name}"] = {"load": {"$raised": raised(error)}}
            continue
        out[f"edited:{name}"] = answers(
            changed,
            show_input=False,
            pairs={
                "itt": pair(changed, "US", "GB", estimand="itt"),
                "late_absolute": pair(changed, "US", "GB", estimand="late", value_scale="absolute"),
                "late_relative": pair(changed, "US", "GB", estimand="late", value_scale="relative"),
                "compliance_absolute": pair(
                    changed, "US", "GB", estimand="compliance", value_scale="absolute"
                ),
            },
        )
    out["two_results_concatenated"] = answers(
        BreakoutEstimates([*rows, *restored]),
        show_input=False,
        pairs={"itt": pair([*rows, *restored], "US", "GB", estimand="itt")},
    )
    return out


def contrast_of(rows: Any, a: str = "US", b: str = "GB", **options: Any) -> Any:
    return attempt(lambda: segment_contrast(rows, a, b, **options))


@call(
    "rows.contrast_normal_rows",
    "contrast of Normal-reference rows: variance back-solved from the stored interval",
)
def _rows_contrast_normal_rows() -> Any:
    out: dict[str, Any] = {}
    for level in (0.95, 0.9, 0.5):
        for moments in (True, False):
            name = f"level_{level}:{'with' if moments else 'without'}_moments"
            options = {"level": level, "moments": moments}
            out[f"relative:{name}"] = contrast_of(relative_rows(TWO_MOMENTS, lift_options=options))
            out[f"absolute_itt:{name}"] = contrast_of(
                absolute_rows(TWO_MOMENTS, estimand="itt", lift_options=options)
            )
    stamped = {"level": 0.9, "alpha": 0.1, "moments": False}
    out["relative:alpha_stamped"] = contrast_of(relative_rows(TWO_MOMENTS, lift_options=stamped))
    out["relative:mixed_levels"] = contrast_of(
        BreakoutEstimates(
            [
                segment_row("US", interval(0.20, 0.05, level=0.95, moments=False)),
                segment_row("GB", interval(0.10, 0.04, level=0.8, moments=False)),
            ]
        )
    )
    out["relative:order_reversed"] = contrast_of(relative_rows(TWO_MOMENTS), "GB", "US")
    out["absolute_itt:effects_below_minus_one"] = contrast_of(
        absolute_rows({"US": (-3.0, 0.5), "GB": (-1.0, 0.4)}, estimand="itt")
    )
    out["relative:prior_marker_near_flat"] = contrast_of(
        relative_rows(TWO_MOMENTS, prior_shrunk=True)
    )
    return out


@call(
    "rows.contrast_t_rows",
    "contrast of t-reference rows: from their saved moments, refused without them",
)
def _rows_contrast_t_rows() -> Any:
    t_options = {"reference": "t", "df": 12.0}
    with_moments = relative_rows(
        TWO_MOMENTS, lift_options=t_options, reference_kind="t", reference_df=12.0
    )
    without = relative_rows(
        TWO_MOMENTS,
        lift_options={**t_options, "moments": False},
        reference_kind="t",
        reference_df=12.0,
    )
    absolute_with = absolute_rows(
        TWO_MOMENTS, estimand="itt", lift_options=t_options, reference_kind="t", reference_df=12.0
    )
    absolute_without = absolute_rows(
        TWO_MOMENTS,
        estimand="itt",
        lift_options={**t_options, "moments": False},
        reference_kind="t",
        reference_df=12.0,
    )
    one_without = BreakoutEstimates([with_moments[0], without[1]])
    dof_only = relative_rows(TWO_MOMENTS, lift_options={"reference": "t", "df": 12.0}, dof=12.0)
    return {
        "relative:with_moments": contrast_of(with_moments),
        "relative:without_moments": contrast_of(without),
        "relative:one_row_without_moments": contrast_of(one_without),
        "absolute:with_moments": contrast_of(absolute_with),
        "absolute:without_moments": contrast_of(absolute_without),
        "relative:dof_field_only_reads_normal": contrast_of(dof_only),
        "relative:zero_standard_error": attempt(
            lambda: segment_contrast(
                BreakoutEstimates(
                    [
                        with_moments[0],
                        segment_row(
                            "GB",
                            Estimate(
                                value=0.1, lb=0.0, ub=0.2, level=0.95, log_mean=0.1, log_se=0.0
                            ),
                            reference_kind="t",
                            reference_df=12.0,
                        ),
                    ]
                ),
                "US",
                "GB",
            )
        ),
    }


@call(
    "rows.contrast_open_rows",
    "contrast of one-sided rows: the kept bound recovers the variance at the row's full tail",
)
def _rows_contrast_open_rows() -> Any:
    out: dict[str, Any] = {}
    for side, alternative in (("upper", "greater"), ("lower", "less")):
        for moments in (True, False):
            for level in (0.95, 0.5):
                name = f"{side}:{'with' if moments else 'without'}_moments:level_{level}"
                options = {"open_side": side, "moments": moments, "level": level}
                out[f"relative:{name}"] = contrast_of(
                    relative_rows(TWO_MOMENTS, lift_options=options, alternative=alternative)
                )
                out[f"absolute_itt:{name}"] = contrast_of(
                    absolute_rows(
                        TWO_MOMENTS, estimand="itt", lift_options=options, alternative=alternative
                    )
                )
                out[f"absolute_late:{name}"] = contrast_of(
                    absolute_rows(TWO_MOMENTS, lift_options=options, alternative=alternative)
                )
    # A kept bound on the wrong side of the point gives a negative recovered standard error.
    for scale, build in (("relative", relative_rows), ("absolute_itt", absolute_rows)):
        extra = {} if scale == "relative" else {"estimand": "itt"}
        good = build(TWO_MOMENTS, lift_options={"open_side": "upper", "moments": False}, **extra)
        point = good[1].lift.value
        for name, bound in (("bound_above_point", point + 0.05), ("bound_at_point", point)):
            bad = good[1].model_copy(
                update={
                    "lift": Estimate(
                        value=point, lb=bound, open_side="upper", level=0.95, alpha=0.05
                    )
                }
            )
            out[f"{scale}:{name}"] = contrast_of(BreakoutEstimates([good[0], bad]))
    out["relative:open_and_closed_pair"] = contrast_of(
        BreakoutEstimates(
            [
                relative_rows(TWO_MOMENTS, lift_options={"open_side": "upper", "moments": False})[
                    0
                ],
                relative_rows(TWO_MOMENTS, lift_options={"moments": False})[1],
            ]
        )
    )
    return out


@call(
    "rows.contrast_raw_evidence",
    "LATE and absolute-uptake rows contrast their saved Wald moments; without them refused",
)
def _rows_contrast_raw_evidence() -> Any:
    out: dict[str, Any] = {}
    for estimand, scale in (
        ("late", "absolute"),
        ("late", "relative"),
        ("compliance", "absolute"),
        ("compliance", "relative"),
        ("itt", "absolute"),
    ):
        build = absolute_rows if scale == "absolute" else relative_rows
        extra = {"estimand": estimand}
        name = f"{estimand}:{scale}"
        out[f"{name}:with_moments"] = contrast_of(build(TWO_MOMENTS, **extra))
        out[f"{name}:without_moments"] = contrast_of(
            build(TWO_MOMENTS, lift_options={"moments": False}, **extra)
        )
        out[f"{name}:open_without_moments"] = contrast_of(
            build(TWO_MOMENTS, lift_options={"moments": False, "open_side": "upper"}, **extra)
        )
        point_only = [
            segment_row(segment, Estimate(value=value), estimand=estimand, value_scale=scale)
            for segment, (value, _) in TWO_MOMENTS.items()
        ]
        out[f"{name}:point_only"] = contrast_of(BreakoutEstimates(point_only))
    return out


@call(
    "refusal.contrast_scope",
    "contrast scope: a label absent or repeated, two groupings, an unavailable row",
)
def _refusal_contrast_scope() -> Any:
    rows = relative_rows(first(FIVE_MOMENTS, 3))
    other_metric = relative_rows(TWO_MOMENTS, metric="orders")
    excluded = segment_row("FR", None, excluded="few_units")
    out = {
        "absent_first": contrast_of(rows, "XX", "GB"),
        "absent_second": contrast_of(rows, "US", "XX"),
        "both_absent": contrast_of(rows, "XX", "YY"),
        "no_rows": contrast_of(BreakoutEstimates([])),
        "repeated_label": contrast_of(BreakoutEstimates([*rows, *other_metric])),
        "same_segment_twice": contrast_of(rows, "US", "US"),
        "excluded_first": contrast_of(BreakoutEstimates([*rows, excluded]), "FR", "US"),
        "excluded_second": contrast_of(BreakoutEstimates([*rows, excluded]), "US", "FR"),
    }
    for name, fields in (
        ("metric", {"metric": "orders"}),
        ("method", {"method": "cuped"}),
        ("group_id", {"group_id": "variant_b"}),
        ("dimension", {"dimension": "device"}),
        ("source", {"source": "orders"}),
        ("estimand", {"estimand": "compliance"}),
        ("value_scale", {"value_scale": "absolute"}),
        ("analysis_population", {"analysis_population": "triggered"}),
        ("method_role_alone_is_not_scope", {"method_role": "sensitivity"}),
    ):
        mixed = BreakoutEstimates([rows[0], rows[1].model_copy(update=fields)])
        out[f"differs_in:{name}"] = contrast_of(mixed)
    return out


def with_reference(rows: Any, **fields: Any) -> Any:
    return BreakoutEstimates([row.model_copy(update=fields) for row in rows])


@call(
    "rows.heterogeneity_rebuild",
    "raw rows at another alpha: rebuilt on their own reference, kept, withheld or refused",
)
def _rows_heterogeneity_rebuild() -> Any:
    three = first(FIVE_MOMENTS, 3)
    alphas = REBUILDS
    t_rows = relative_rows(
        three,
        lift_options={"reference": "t", "df": 9.0},
        reference_kind="t",
        reference_df=9.0,
        abs_diff=1.0,
        abs_se=0.5,
        abs_reference_kind="t",
        abs_reference_df=7.0,
    )
    variants = {
        "normal": relative_rows(three, abs_diff=1.0, abs_se=0.5),
        "t_reference": t_rows,
        "t_sidecar_missing_reference": with_reference(
            t_rows, abs_reference_kind=None, abs_reference_df=None
        ),
        "sidecar_score": with_reference(t_rows, abs_reference_kind="score", abs_reference_df=None),
        "level_not_stamped": BreakoutEstimates(
            [
                segment_row(name, Estimate(value=math.expm1(mean), log_mean=mean, log_se=se))
                for name, (mean, se) in three.items()
            ]
        ),
        "alpha_stamped_0.1": relative_rows(three, lift_options={"level": 0.9, "alpha": 0.1}),
        "selected_by_family": relative_rows(
            three,
            discovery=True,
            family_axes=("metric", "arm", "segment"),
            family_q=0.1,
            family_threshold=0.03,
            role="exploratory",
            abs_diff=1.0,
            abs_se=0.5,
        ),
        "unselected_in_family": relative_rows(
            three, discovery=False, family_q=0.1, abs_diff=1.0, abs_se=0.5
        ),
        "one_sided": relative_rows(
            three,
            lift_options={"open_side": "upper"},
            alternative="greater",
            abs_diff=1.0,
            abs_se=0.5,
        ),
        "one_sided_selected": relative_rows(
            three, lift_options={"open_side": "upper"}, alternative="greater", discovery=True
        ),
        "without_moments": relative_rows(three, lift_options={"moments": False}),
    }
    return {
        name: answers(rows, show_input=False, heterogeneity_options=alphas, rollout_options={})
        for name, rows in variants.items()
    }


@call(
    "rows.heterogeneity_absolute_primary",
    "absolute-primary rows: saved moments, a rebuilt Normal interval, or left out of the pass",
)
def _rows_heterogeneity_absolute_primary() -> Any:
    three = first(FIVE_MOMENTS, 3)
    alphas = {"matching": {}, "alpha_0.1": {"alpha": 0.1}}
    no_moments = {"moments": False}
    t_options = {"reference": "t", "df": 9.0}
    variants = {
        "late_with_moments": absolute_rows(three),
        "late_without_moments": absolute_rows(three, lift_options=no_moments),
        "late_one_without_moments": BreakoutEstimates(
            [
                *absolute_rows(first(three, 2)),
                *absolute_rows({"DE": three["DE"]}, lift_options=no_moments),
            ]
        ),
        "compliance_without_moments": absolute_rows(
            three, estimand="compliance", lift_options=no_moments
        ),
        "itt_with_moments": absolute_rows(three, estimand="itt"),
        "itt_without_moments": absolute_rows(three, estimand="itt", lift_options=no_moments),
        "itt_without_moments_level_0.9": absolute_rows(
            three, estimand="itt", lift_options={**no_moments, "level": 0.9}
        ),
        "itt_t_reference": absolute_rows(
            three, estimand="itt", lift_options=t_options, reference_kind="t", reference_df=9.0
        ),
        "itt_t_reference_without_moments": absolute_rows(
            three,
            estimand="itt",
            lift_options={**t_options, **no_moments},
            reference_kind="t",
            reference_df=9.0,
        ),
        "itt_open_with_moments": absolute_rows(
            three, estimand="itt", lift_options={"open_side": "upper"}, alternative="greater"
        ),
        "itt_open_without_moments": absolute_rows(
            three,
            estimand="itt",
            lift_options={"open_side": "upper", **no_moments},
            alternative="greater",
        ),
        "itt_point_only": BreakoutEstimates(
            [
                segment_row(name, Estimate(value=mean), estimand="itt", value_scale="absolute")
                for name, (mean, _) in three.items()
            ]
        ),
        "itt_selected_by_family": absolute_rows(three, estimand="itt", discovery=True),
        "itt_zero_standard_error": BreakoutEstimates(
            [
                *absolute_rows(first(three, 2), estimand="itt"),
                segment_row(
                    "DE",
                    Estimate(value=0.1, lb=0.1, ub=0.1, level=0.95, log_mean=0.1, log_se=0.0),
                    estimand="itt",
                    value_scale="absolute",
                ),
            ]
        ),
        "effects_below_minus_one": absolute_rows(
            {"US": (-3.0, 0.5), "GB": (-1.0, 0.4), "DE": (0.0, 0.3)}, estimand="itt"
        ),
    }
    return {
        name: answers(rows, show_input=False, heterogeneity_options=alphas)
        for name, rows in variants.items()
    }


@call(
    "rows.heterogeneity_unusable",
    "segments unusable on one scale only, excluded upstream, or informational at another alpha",
)
def _rows_heterogeneity_unusable() -> Any:
    three = first(FIVE_MOMENTS, 3)
    live = relative_rows(three, abs_diff=1.0, abs_se=0.5)
    alphas = {"matching": {}, "alpha_0.1": {"alpha": 0.1}}

    def swapped(index: int, **fields: Any) -> Any:
        rows = list(live)
        rows[index] = rows[index].model_copy(update=fields)
        return BreakoutEstimates(rows)

    zero_se = Estimate(value=0.1, lb=0.0, ub=0.2, level=0.95, log_mean=0.1, log_se=0.0)
    selected_zero = segment_row("DE", zero_se, discovery=True, abs_diff=1.0, abs_se=0.5)
    one_sided_zero = segment_row("DE", zero_se, alternative="greater", abs_diff=1.0, abs_se=0.5)
    variants = {
        "absolute_sidecar_missing_on_one": swapped(2, abs_diff=None, abs_se=None),
        "absolute_sidecar_zero_on_one": swapped(2, abs_se=0.0),
        "absolute_sidecar_missing_on_all": with_reference(live, abs_diff=None, abs_se=None),
        "relative_zero_standard_error_on_one": swapped(2, lift=zero_se),
        "relative_moments_missing_on_one": swapped(2, lift=interval(-0.02, 0.06, moments=False)),
        "relative_zero_error_selected": BreakoutEstimates([*live[:2], selected_zero]),
        "relative_zero_error_one_sided": BreakoutEstimates([*live[:2], one_sided_zero]),
        "upstream_design_excluded": BreakoutEstimates(
            [
                *live,
                segment_row("FR", None, excluded="few_units"),
                segment_row("IT", None, excluded="no_control_arm"),
                segment_row("ES", None, excluded="no_treatment_arm"),
            ]
        ),
        "upstream_outcome_excluded": BreakoutEstimates(
            [
                *live,
                segment_row("FR", None, excluded="zero_variance"),
                segment_row("IT", None, excluded="nonpositive_mean"),
                segment_row("ES", None, excluded="extreme_ratio"),
                segment_row("PT", None, excluded="estimation_failed"),
                segment_row("NL", None, excluded="missing_metric_observations"),
                segment_row("BE", None, excluded="prior_grid_truncated"),
                segment_row("SE", None, excluded="reference_not_normal"),
            ]
        ),
        "one_live_one_unusable": BreakoutEstimates([live[0], segment_row("GB", zero_se)]),
        "baseline_at_true_null": BreakoutEstimates(
            [*live[:2], segment_row("DE", interval(0.0, 0.06), abs_diff=0.0, abs_se=0.5)]
        ),
    }
    return {
        name: answers(rows, show_input=False, heterogeneity_options=alphas)
        for name, rows in variants.items()
    }


@call(
    "rows.pooled_interval",
    "the pooled interval: HKSJ, its plug-in fallback on identical segments, k from 2 to 5",
)
def _rows_pooled_interval() -> Any:
    out: dict[str, Any] = {}
    for count in (2, 3, 4, 5):
        out[f"k_{count}"] = answers(
            relative_rows(first(FIVE_MOMENTS, count), abs_diff=1.0, abs_se=0.5),
            show_input=False,
            heterogeneity_options=ALPHAS,
        )
    identical = dict.fromkeys(("US", "GB", "DE"), (0.1, 0.04))
    out["identical_segments"] = answers(
        relative_rows(identical, abs_diff=1.0, abs_se=0.5), show_input=False
    )
    # HKSJ is degenerate below 1e-8 of the plug-in variance; here that ratio is (d / 0.04) ** 2.
    for name, d in (
        ("far_below_degenerate_ratio", 1e-9),
        ("just_below_degenerate_ratio", 3.9e-6),
        ("just_above_degenerate_ratio", 4.1e-6),
        ("far_above_degenerate_ratio", 1e-3),
    ):
        spread = {"US": (0.10, 0.04), "GB": (0.10 + d, 0.04), "DE": (0.10 - d, 0.04)}
        out[name] = answers(relative_rows(spread, abs_diff=1.0, abs_se=0.5), show_input=False)
    return out


@call(
    "rows.exact_binomial",
    "exact-binomial rows: delta moments from counts, the interval re-inverted at another alpha",
)
def _rows_exact_binomial() -> Any:
    columns = units(900, seed=4)
    out = {}
    for side in ("two-sided", "greater", "less"):
        for correction in ("bh", "none"):
            rows = segment_rows(
                table(columns), metrics=[CONVERTED], plan=plan(correction, alternative=side)
            )
            out[f"{side}:{correction}"] = answers(
                rows,
                heterogeneity_options=ALPHAS
                | {"alpha_0.2": {"alpha": 0.2}, "alpha_1e-12": {"alpha": 1e-12}},
            )
    return out


@call(
    "refusal.segment_estimate_row",
    "a SegmentEstimate without a lift needs its reason; require_lift refuses an excluded row",
)
def _refusal_segment_estimate_row() -> Any:
    identity = {
        "metric": "revenue",
        "method": "unadjusted",
        "method_role": "decision",
        "group_id": "treatment",
        "dimension": "country",
        "dimension_value": "US",
        "source": None,
        "scale": "relative",
        "estimator": "raw",
        "shrink_k": None,
        "baseline": None,
    }
    excluded = SegmentEstimate(**identity, excluded="few_units", lift=None)
    live = SegmentEstimate(**identity, excluded=None, lift=Estimate(value=0.1))
    return {
        "no_lift_no_reason": attempt(lambda: SegmentEstimate(**identity, excluded=None, lift=None)),
        "excluded_row": attempt(lambda: excluded),
        "require_lift_on_excluded": attempt(excluded.require_lift),
        "require_lift_on_live": attempt(live.require_lift),
        "unknown_reason": attempt(
            lambda: SegmentEstimate(**identity, excluded="because", lift=None)
        ),
        "from_a_result": attempt(
            lambda: [
                attempt(row.require_lift)
                for row in segment_heterogeneity(
                    BreakoutEstimates(
                        [*relative_rows(TWO_MOMENTS), segment_row("FR", None, excluded="few_units")]
                    )
                ).segments
            ]
        ),
    }


# --------------------------------------------------------------------------------------
# The array functions: increment.estimation and increment.estimation.meta
# --------------------------------------------------------------------------------------

EST5 = [0.20, 0.10, -0.02, 0.05, 0.12]
VAR5 = [0.0025, 0.0016, 0.0036, 0.0009, 0.0064]
# Two estimates millions of standard errors apart, beside a much noisier one: the tau
# posterior is a spike the integration cannot resolve within its budget.
HARD_EST = [519561.5, -376531.8, -188640.2]
HARD_VAR = [1.9e-4, 43.56, 9e-4]

BAD_ARRAYS: dict[str, tuple[Any, Any]] = {
    "lengths_differ": ([0.1, 0.2, 0.3], [0.01, 0.02]),
    "two_dimensional": ([[0.1, 0.2], [0.3, 0.4]], [[0.01, 0.02], [0.03, 0.04]]),
    "one_segment": ([0.1], [0.01]),
    "empty": ([], []),
    "scalar": (0.1, 0.01),
    "estimate_nan": ([0.1, math.nan], [0.01, 0.02]),
    "estimate_infinite": ([0.1, math.inf], [0.01, 0.02]),
    "variance_zero": ([0.1, 0.2], [0.01, 0.0]),
    "variance_negative": ([0.1, 0.2], [0.01, -0.02]),
    "variance_nan": ([0.1, 0.2], [0.01, math.nan]),
    "variance_infinite": ([0.1, 0.2], [0.01, math.inf]),
    "text": (["a", "b"], [0.01, 0.02]),
    "none": (None, None),
}
ARRAY_ALPHAS = {
    "default": {},
    "0.1": {"alpha": 0.1},
    "1e-300": {"alpha": 1e-300},
    "below_one": {"alpha": math.nextafter(1.0, 0.0)},
    "smallest_float": {"alpha": 5e-324},
    "zero": {"alpha": 0.0},
    "one": {"alpha": 1.0},
    "negative": {"alpha": -0.1},
    "nan": {"alpha": math.nan},
}


@call(
    "arrays.cochran_q", "cochran_q: Q, DL tau-squared and I-squared by k, by Q against k, by alpha"
)
def _arrays_cochran_q() -> Any:
    out: dict[str, Any] = {
        f"k_{k}": attempt(lambda k=k: cochran_q(EST5[:k], VAR5[:k])) for k in (2, 3, 4, 5)
    }
    out["k_6"] = attempt(lambda: cochran_q([*EST5, 0.3], [*VAR5, 0.004]))
    out["numpy_arrays"] = attempt(lambda: cochran_q(np.array(EST5), np.array(VAR5)))
    out["tuples"] = attempt(lambda: cochran_q(tuple(EST5), tuple(VAR5)))
    out["homogeneous_q_zero"] = attempt(lambda: cochran_q([0.1] * 5, VAR5))
    out["q_below_df"] = attempt(lambda: cochran_q([0.10, 0.11, 0.09, 0.10, 0.105], VAR5))
    out["q_between_df_and_k"] = attempt(lambda: cochran_q([0.10, 0.19, 0.02, 0.10, 0.12], VAR5))
    out["q_just_above_k"] = attempt(lambda: cochran_q([0.10, 0.20, 0.01, 0.10, 0.12], VAR5))
    out["paper_table_ii"] = attempt(
        lambda: cochran_q([0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0], [1.0 / 0.494] * 7)
    )
    out["large_offset"] = attempt(lambda: cochran_q([e + 1e9 for e in EST5], VAR5))
    out["reordered"] = attempt(lambda: cochran_q(EST5[::-1], VAR5[::-1]))
    out["near_overflow"] = attempt(lambda: cochran_q([1e150, -1e150, 0.0], [1e290, 1e290, 1e290]))
    out["tiny_variances"] = attempt(lambda: cochran_q(EST5, [v * 1e-300 for v in VAR5]))
    for name, options in ARRAY_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(lambda o=options: cochran_q(EST5, VAR5, **o))
    for name, (est, var) in BAD_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda e=est, v=var: cochran_q(e, v))
    return out


@call(
    "arrays.hksj_pooled_mean", "hksj_pooled_mean: pooled mean and interval; tau2 and alpha domains"
)
def _arrays_hksj_pooled_mean() -> Any:
    out: dict[str, Any] = {
        f"k_{k}": attempt(lambda k=k: hksj_pooled_mean(EST5[:k], VAR5[:k], 0.002))
        for k in (2, 3, 5)
    }
    for name, tau2 in (
        ("zero", 0.0),
        ("large", 10.0),
        ("huge", 1e300),
        ("negative", -0.001),
        ("nan", math.nan),
        ("infinite", math.inf),
        ("none", None),
    ):
        out[f"tau2:{name}"] = attempt(lambda t=tau2: hksj_pooled_mean(EST5, VAR5, t))
    out["identical_estimates"] = attempt(lambda: hksj_pooled_mean([0.1] * 3, VAR5[:3], 0.0))
    # Degenerate below 1e-8 of the plug-in variance; with equal variances v the ratio is d*d/v.
    for name, d in (
        ("far_below_degenerate_ratio", 1e-9),
        ("just_below_degenerate_ratio", 3.9e-6),
        ("just_above_degenerate_ratio", 4.1e-6),
    ):
        out[name] = attempt(
            lambda d=d: hksj_pooled_mean([0.1, 0.1 + d, 0.1 - d], [0.0016] * 3, 0.0)
        )
        out[f"{name}:with_tau2"] = attempt(
            lambda d=d: hksj_pooled_mean([0.1, 0.1 + d, 0.1 - d], [0.0016] * 3, 0.01)
        )
    out["large_offset"] = attempt(lambda: hksj_pooled_mean([e + 1e9 for e in EST5], VAR5, 0.002))
    for name, options in ARRAY_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(lambda o=options: hksj_pooled_mean(EST5, VAR5, 0.002, **o))
    for name, (est, var) in BAD_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda e=est, v=var: hksj_pooled_mean(e, v, 0.0))
    return out


@call(
    "arrays.pairwise_contrast",
    "pairwise_contrast_arrays: difference, standard error and Wald interval; its domains",
)
def _arrays_pairwise_contrast() -> Any:
    out: dict[str, Any] = {
        "typical": attempt(lambda: pairwise_contrast_arrays(0.20, 0.0025, 0.10, 0.0016)),
        "reversed": attempt(lambda: pairwise_contrast_arrays(0.10, 0.0016, 0.20, 0.0025)),
        "equal": attempt(lambda: pairwise_contrast_arrays(0.1, 0.01, 0.1, 0.01)),
        "large_offset": attempt(
            lambda: pairwise_contrast_arrays(1e9 + 0.2, 0.0025, 1e9 + 0.1, 0.0016)
        ),
        "near_overflow": attempt(lambda: pairwise_contrast_arrays(1e308, 1e300, -1e308, 1e300)),
        "variance_sum_overflows": attempt(
            lambda: pairwise_contrast_arrays(0.2, 1.5e308, 0.1, 1.5e308)
        ),
        "tiny_variances": attempt(lambda: pairwise_contrast_arrays(0.2, 5e-324, 0.1, 5e-324)),
    }
    for name, options in ARRAY_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(
            lambda o=options: pairwise_contrast_arrays(0.20, 0.0025, 0.10, 0.0016, **o)
        )
    for name, args in (
        ("var_a_zero", (0.2, 0.0, 0.1, 0.01)),
        ("var_a_negative", (0.2, -0.01, 0.1, 0.01)),
        ("var_a_nan", (0.2, math.nan, 0.1, 0.01)),
        ("var_a_infinite", (0.2, math.inf, 0.1, 0.01)),
        ("var_b_zero", (0.2, 0.01, 0.1, 0.0)),
        ("var_b_nan", (0.2, 0.01, 0.1, math.nan)),
        ("both_variances_bad", (0.2, 0.0, 0.1, 0.0)),
        ("est_a_nan", (math.nan, 0.01, 0.1, 0.01)),
        ("est_b_infinite", (0.2, 0.01, math.inf, 0.01)),
        ("text", ("0.2", 0.01, 0.1, 0.01)),
    ):
        out[f"refused:{name}"] = attempt(lambda a=args: pairwise_contrast_arrays(*a))
    return out


ARRAY_TAUS = {
    "default": {},
    "0.1": {"tau_prior_scale": 0.1},
    "1.0": {"tau_prior_scale": 1.0},
    "0.001": {"tau_prior_scale": 0.001},
    "1e-300": {"tau_prior_scale": 1e-300},
    "1e300": {"tau_prior_scale": 1e300},
    "zero": {"tau_prior_scale": 0.0},
    "negative": {"tau_prior_scale": -0.3},
    "nan": {"tau_prior_scale": math.nan},
    "infinite": {"tau_prior_scale": math.inf},
}


@call(
    "arrays.marginalized_segment_intervals",
    "marginalized_segment_intervals: shrunken estimates, shrinkage and intervals; the integration",
)
def _arrays_marginalized_segment_intervals() -> Any:
    out: dict[str, Any] = {
        f"k_{k}": attempt(lambda k=k: marginalized_segment_intervals(EST5[:k], VAR5[:k]))
        for k in (2, 3, 5)
    }
    out["k_40"] = attempt(
        lambda: marginalized_segment_intervals(
            [0.01 * ((7 * i) % 11) for i in range(40)],
            [0.001 + 0.0001 * (i % 5) for i in range(40)],
        )
    )
    out["identical_estimates"] = attempt(
        lambda: marginalized_segment_intervals([0.1] * 4, VAR5[:4])
    )
    out["equal_variances"] = attempt(lambda: marginalized_segment_intervals(EST5, [0.002] * 5))
    out["reordered"] = attempt(lambda: marginalized_segment_intervals(EST5[::-1], VAR5[::-1]))
    out["large_offset"] = attempt(
        lambda: marginalized_segment_intervals([e + 1e9 for e in EST5], VAR5)
    )
    out["scaled_units_1e6"] = attempt(
        lambda: marginalized_segment_intervals(
            [e * 1e6 for e in EST5], [v * 1e12 for v in VAR5], tau_prior_scale=0.3e6
        )
    )
    # Spread far beyond the prior scale: the first support window must be opened.
    out["spread_far_beyond_prior"] = attempt(
        lambda: marginalized_segment_intervals([0.0, 50.0, -40.0, 90.0], [0.01, 0.02, 0.01, 0.03])
    )
    out["spread_beyond_a_narrow_prior"] = attempt(
        lambda: marginalized_segment_intervals(EST5, VAR5, tau_prior_scale=1e-6)
    )
    # A posterior far narrower than the prior: the window is narrowed onto it.
    out["posterior_far_narrower_than_prior"] = attempt(
        lambda: marginalized_segment_intervals(
            [0.0, 1.0, -1.0, 2.0, -2.0, 0.5], [1e-8] * 6, tau_prior_scale=300.0
        )
    )
    out["variance_ratio_1e12"] = attempt(
        lambda: marginalized_segment_intervals([0.1, 0.2, 0.3], [1e-8, 1e4, 1.0])
    )
    out["variance_ratio_beyond_range"] = attempt(
        lambda: marginalized_segment_intervals([0.1, 0.2], [1e-300, 1e300])
    )
    out["spread_beyond_range"] = attempt(
        lambda: marginalized_segment_intervals([1e200, -1e200, 0.0], [1e-10] * 3)
    )
    out["spread_at_range_edge"] = attempt(
        lambda: marginalized_segment_intervals([1e140, -1e140, 0.0], [1e-10] * 3)
    )
    out["deviation_beyond_range_span_within"] = attempt(
        lambda: marginalized_segment_intervals([0.0, 0.0, 0.0, 0.0, 1.5e150], [1.0] * 5)
    )
    out["budget_spent_window_above_zero"] = attempt(
        lambda: marginalized_segment_intervals(HARD_EST, HARD_VAR)
    )
    out["budget_spent_window_from_zero"] = attempt(
        lambda: marginalized_segment_intervals(
            [523205.0, -214172.0], [5.24, 1.09e-7], tau_prior_scale=2.2e-6
        )
    )
    out["same_estimates_wide_prior_resolves"] = attempt(
        lambda: marginalized_segment_intervals(HARD_EST, HARD_VAR, tau_prior_scale=1e6)
    )
    for name, options in ARRAY_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(
            lambda o=options: marginalized_segment_intervals(EST5, VAR5, **o)
        )
    for name, options in ARRAY_TAUS.items():
        out[f"tau:{name}"] = attempt(
            lambda o=options: marginalized_segment_intervals(EST5, VAR5, **o)
        )
    for name, (est, var) in BAD_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda e=est, v=var: marginalized_segment_intervals(e, v))
    return out


@call(
    "arrays.marginalized_model",
    "MarginalizedSegmentIntervals built directly: its shape, level and order checks",
)
def _arrays_marginalized_model() -> Any:
    good = {
        "k": 2,
        "theta": np.array([0.1, 0.2]),
        "shrink_k": np.array([0.5, 0.6]),
        "lb": np.array([0.0, 0.1]),
        "ub": np.array([0.2, 0.3]),
        "level": 0.95,
        "alpha": 0.05,
    }

    def built(**changes: Any) -> Any:
        return attempt(lambda: MarginalizedSegmentIntervals(**(good | changes)))

    return {
        "valid": built(),
        "level_contradicts_alpha": built(level=0.9),
        "alpha_zero": built(alpha=0.0, level=1.0),
        "alpha_one": built(alpha=1.0, level=0.0),
        "alpha_smallest_float": built(alpha=5e-324, level=1.0),
        "wrong_length": built(theta=np.array([0.1, 0.2, 0.3])),
        "two_dimensional": built(lb=np.array([[0.0, 0.1]])),
        "k_differs": built(k=3),
        "not_finite": built(shrink_k=np.array([0.5, math.nan])),
        "lb_above_ub": built(lb=np.array([0.3, 0.1])),
        "lb_equals_ub": built(lb=np.array([0.2, 0.3])),
        "lists_not_arrays": built(theta=[0.1, 0.2]),
        "hashable": attempt(lambda: hash(MarginalizedSegmentIntervals(**good))),
    }


@call(
    "arrays.segment_rollout",
    "segment_rollout: subset, offset, value and bias; rollout, no net benefit and refuse",
)
def _arrays_segment_rollout() -> Any:
    out: dict[str, Any] = {
        "default": attempt(lambda: segment_rollout(EST5, VAR5)),
        "k_2": attempt(lambda: segment_rollout(EST5[:2], VAR5[:2])),
        "numpy_arrays": attempt(lambda: segment_rollout(np.array(EST5), np.array(VAR5))),
        "reordered": attempt(lambda: segment_rollout(EST5[::-1], VAR5[::-1])),
        "large_offset": attempt(
            lambda: segment_rollout([e + 1e9 for e in EST5], VAR5, cost_threshold=1e9)
        ),
        "noise_dominated": attempt(lambda: segment_rollout([0.01, -0.01, 0.005], [1.0, 1.0, 1.0])),
        "all_below_cost": attempt(lambda: segment_rollout(EST5, VAR5, cost_threshold=0.21)),
        "estimate_equal_to_cost": attempt(lambda: segment_rollout(EST5, VAR5, cost_threshold=0.20)),
        "all_negative": attempt(lambda: segment_rollout([-0.3, -0.2, -0.25], VAR5[:3])),
        "spread_beyond_range": attempt(lambda: segment_rollout([1e200, -1e200, 0.0], [1e-10] * 3)),
        "cost_beyond_range": attempt(lambda: segment_rollout(EST5, VAR5, cost_threshold=-1e300)),
        "budget_spent": attempt(lambda: segment_rollout(HARD_EST, HARD_VAR)),
        "budget_spent_wide_prior_resolves": attempt(
            lambda: segment_rollout(HARD_EST, HARD_VAR, tau_prior_scale=1e6)
        ),
    }
    for cost in (-0.5, -0.05, 0.0, 0.05, 0.1, 0.15, 0.18, 0.25, 0.5, 5.0):
        out[f"cost:{cost}"] = attempt(lambda c=cost: segment_rollout(EST5, VAR5, cost_threshold=c))
    # The offset guard at 2.0: equal variances make s_rms exact, so the cost sits each side.
    flat = [0.0, 0.0, 0.0, 0.0]
    for name, cost in (
        ("below_guard", math.nextafter(0.2, 0.0)),
        ("at_guard", 0.2),
        ("above_guard", math.nextafter(0.2, 1.0)),
    ):
        out[f"offset:{name}"] = attempt(
            lambda c=cost: segment_rollout(flat, [0.01] * 4, cost_threshold=c)
        )
    for name, cost in (
        ("nan", math.nan),
        ("infinite", math.inf),
        ("minus_infinite", -math.inf),
        ("text", "0.1"),
        ("none", None),
    ):
        out[f"refused:cost_{name}"] = attempt(
            lambda c=cost: segment_rollout(EST5, VAR5, cost_threshold=c)
        )
    out["refused:cost_positional"] = attempt(lambda: segment_rollout(EST5, VAR5, 0.1))
    for name, options in ARRAY_TAUS.items():
        out[f"tau:{name}"] = attempt(lambda o=options: segment_rollout(EST5, VAR5, **o))
    for name, (est, var) in BAD_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda e=est, v=var: segment_rollout(e, v))
    return out


@call(
    "arrays.segment_rollout_model",
    "SegmentRollout built directly: its fields must travel together",
)
def _arrays_segment_rollout_model() -> Any:
    good = {
        "k": 2,
        "cost_threshold": 0.0,
        "selected": np.array([True, False]),
        "estimated_offset": -1.0,
        "recommendation": "rollout",
        "policy_value": 0.1,
        "policy_value_raw": 0.12,
        "selection_bias": 0.02,
        "selection_bias_share": 0.02 / 0.12,
    }
    withheld = {
        "policy_value": None,
        "policy_value_raw": None,
        "selection_bias": None,
        "selection_bias_share": None,
    }

    def built(**changes: Any) -> Any:
        return attempt(lambda: SegmentRollout(**(good | changes)))

    return {
        "valid": built(),
        "valid_refuse": built(recommendation="refuse", **withheld),
        "valid_no_net_benefit": built(policy_value=-0.01, recommendation="no_net_benefit"),
        "valid_empty_selection": built(
            policy_value=-0.02,
            policy_value_raw=0.0,
            selection_bias_share=None,
            recommendation="no_net_benefit",
        ),
        "selected_not_bool": built(selected=np.array([1, 0])),
        "selected_wrong_length": built(selected=np.array([True, False, True])),
        "selected_two_dimensional": built(selected=np.array([[True, False]])),
        "values_partly_set": built(selection_bias=None),
        "refuse_with_values": built(recommendation="refuse"),
        "rollout_without_values": built(**withheld),
        "rollout_with_negative_value": built(policy_value=-0.01),
        "no_net_benefit_with_positive_value": built(recommendation="no_net_benefit"),
        "zero_value_is_no_net_benefit": built(policy_value=0.0, recommendation="no_net_benefit"),
        "zero_value_as_rollout": built(policy_value=0.0),
        "share_missing": built(selection_bias_share=None),
        "share_with_zero_raw": built(policy_value_raw=0.0),
        "unknown_recommendation": built(recommendation="hold"),
        "hashable": attempt(lambda: hash(SegmentRollout(**good))),
    }


# --------------------------------------------------------------------------------------
# Planning: the power of Cochran's Q, and sizing a two-segment contrast
# --------------------------------------------------------------------------------------

THETA5 = [0.00, 0.08, 0.20, -0.05, 0.12]
PLAN_VAR5 = [0.004, 0.006, 0.010, 0.003, 0.008]
POWER_ALPHAS = {
    "default": {},
    "0.1": {"alpha": 0.1},
    "0.001": {"alpha": 0.001},
    "1e-300": {"alpha": 1e-300},
    "below_one": {"alpha": math.nextafter(1.0, 0.0)},
    "zero": {"alpha": 0.0},
    "one": {"alpha": 1.0},
    "negative": {"alpha": -0.1},
    "nan": {"alpha": math.nan},
}
BAD_POWER_ARRAYS: dict[str, tuple[Any, Any]] = {
    "lengths_differ": ([0.1, 0.2, 0.3], [0.01, 0.02]),
    "two_dimensional": ([[0.1, 0.2], [0.3, 0.4]], [[0.01, 0.02], [0.03, 0.04]]),
    "theta_two_dimensional_only": ([[0.1, 0.2]], [0.01, 0.02]),
    "one_segment": ([0.1], [0.01]),
    "empty": ([], []),
    "theta_nan": ([0.1, math.nan], [0.01, 0.02]),
    "theta_infinite": ([0.1, math.inf], [0.01, 0.02]),
    "variance_zero": ([0.1, 0.2], [0.01, 0.0]),
    "variance_negative": ([0.1, 0.2], [0.01, -0.02]),
    "variance_nan": ([0.1, 0.2], [0.01, math.nan]),
    "variance_infinite": ([0.1, 0.2], [0.01, math.inf]),
    "variance_and_theta_bad": ([0.1, math.nan], [0.01, 0.0]),
}


@call("planning.joint_q_power_fixed", "joint_q_power_fixed: exact power of Q at named deviations")
def _planning_joint_q_power_fixed() -> Any:
    out: dict[str, Any] = {
        f"k_{k}": attempt(lambda k=k: joint_q_power_fixed(THETA5[:k], PLAN_VAR5[:k]))
        for k in (2, 3, 5)
    }
    out["no_deviation"] = attempt(lambda: joint_q_power_fixed([0.1] * 5, PLAN_VAR5))
    out["common_shift"] = attempt(lambda: joint_q_power_fixed([t + 3.0 for t in THETA5], PLAN_VAR5))
    out["shift_1e9"] = attempt(lambda: joint_q_power_fixed([t + 1e9 for t in THETA5], PLAN_VAR5))
    out["reordered"] = attempt(lambda: joint_q_power_fixed(THETA5[::-1], PLAN_VAR5[::-1]))
    out["numpy_arrays"] = attempt(
        lambda: joint_q_power_fixed(np.array(THETA5), np.array(PLAN_VAR5))
    )
    out["large_noncentrality"] = attempt(lambda: joint_q_power_fixed([0.0, 4.0], [0.01, 0.01]))
    out["noncentrality_just_below_shortcut"] = attempt(
        lambda: joint_q_power_fixed([0.0, 5.9], [0.01, 0.01])
    )
    out["noncentrality_just_above_shortcut"] = attempt(
        lambda: joint_q_power_fixed([0.0, 6.0], [0.01, 0.01])
    )
    out["noncentrality_overflows"] = attempt(
        lambda: joint_q_power_fixed([1e200, -1e200], [1e-10, 1e-10])
    )
    out["difference_overflows"] = attempt(
        lambda: joint_q_power_fixed([1.7e308, -1.7e308], [1.0, 1.0])
    )
    out["tiny_variances"] = attempt(lambda: joint_q_power_fixed(THETA5, [5e-324] * 5))
    out["huge_variances"] = attempt(lambda: joint_q_power_fixed(THETA5, [1e300] * 5))
    for name, options in POWER_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(
            lambda o=options: joint_q_power_fixed(THETA5, PLAN_VAR5, **o)
        )
    for name, (theta, var) in BAD_POWER_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda t=theta, v=var: joint_q_power_fixed(t, v))
    return out


@call(
    "planning.joint_q_power_random",
    "joint_q_power_random: power of Q under a random-effects spread; equal and unequal variances",
)
def _planning_joint_q_power_random() -> Any:
    equal = [0.01] * 5
    out: dict[str, Any] = {}
    for tau in (0.0, 0.05, 0.1, 0.5, 10.0, 1e150):
        out[f"equal:tau_{tau}"] = attempt(lambda t=tau: joint_q_power_random(t, equal))
        out[f"unequal:tau_{tau}"] = attempt(lambda t=tau: joint_q_power_random(t, PLAN_VAR5))
    out["k_2"] = attempt(lambda: joint_q_power_random(0.1, PLAN_VAR5[:2]))
    out["documented_k5_v1_tau_0.5"] = attempt(lambda: joint_q_power_random(0.5, [1.0] * 5))
    out["nearly_equal_within_tolerance"] = attempt(
        lambda: joint_q_power_random(0.1, [0.01, 0.01 * (1 + 1e-13), 0.01])
    )
    out["nearly_equal_outside_tolerance"] = attempt(
        lambda: joint_q_power_random(0.1, [0.01, 0.01 * (1 + 1e-11), 0.01])
    )
    out["reordered"] = attempt(lambda: joint_q_power_random(0.1, PLAN_VAR5[::-1]))
    out["numpy_array"] = attempt(lambda: joint_q_power_random(0.1, np.array(PLAN_VAR5)))
    for name, options in POWER_ALPHAS.items():
        out[f"alpha:{name}"] = attempt(lambda o=options: joint_q_power_random(0.1, PLAN_VAR5, **o))
    for name, tau in (
        ("negative", -0.1),
        ("nan", math.nan),
        ("infinite", math.inf),
        ("text", "0.1"),
        ("none", None),
    ):
        out[f"refused:tau_{name}"] = attempt(lambda t=tau: joint_q_power_random(t, PLAN_VAR5))
    for name, (_, var) in BAD_POWER_ARRAYS.items():
        out[f"refused:{name}"] = attempt(lambda v=var: joint_q_power_random(0.1, v))
    return out


STANDARD = ArmPlanningProcedure.standard
MEAN_BASELINE = Baseline(mean=1.0, var=2.0)
RATE_BASELINE = Baseline.from_proportion(0.3)
CLUSTER_BASELINE = Baseline(mean=1.0, var=2.0, avg_cluster_size=20.0, icc=0.05)
CUPED_METHOD = MethodSpec(name="cuped", variance_reduction="cuped")


def pairwise(
    baseline: Any,
    procedure: Any,
    *,
    r_a: float = 0.2,
    r_b: float = 0.05,
    q_a: float = 0.3,
    q_b: float = 0.3,
    n: Any = 20000,
    **options: Any,
) -> dict[str, Any]:
    """The three segment-pairwise solvers on one plan, and the size replayed one unit below."""
    out: dict[str, Any] = {
        "required": attempt(
            lambda: segment_pairwise_required_sample_size(
                r_a, r_b, q_a, q_b, baseline, procedure, **options
            )
        ),
        "achieved": attempt(
            lambda: segment_pairwise_achieved_power(
                n, r_a, r_b, q_a, q_b, baseline, procedure, **options
            )
        ),
        "mde": attempt(
            lambda: segment_pairwise_minimum_detectable_effect(
                n, q_a, q_b, baseline, procedure, **options
            )
        ),
    }
    try:
        size = segment_pairwise_required_sample_size(
            r_a, r_b, q_a, q_b, baseline, procedure, **options
        ).n_per_arm
    except Exception:
        return out
    for name, at in (("at_required", size), ("one_below_required", size - 1)):
        out[f"achieved:{name}"] = attempt(
            lambda at=at: segment_pairwise_achieved_power(
                at, r_a, r_b, q_a, q_b, baseline, procedure, **options
            )
        )
    return out


def plans(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Each named plan's solver outputs, or the refusal its own declaration raised."""
    out: dict[str, Any] = {}
    for name, build in cases.items():
        try:
            out[name] = build()
        except Exception as error:
            out[name] = {"declare": {"$raised": raised(error)}}
    return out


def winsorized(procedure: Any, kind: str) -> Any:
    """The plan with its metric winsorized at a fixed value or at a percentile."""
    metric = procedure.metric.model_copy(update={"winsorization": kind})
    return procedure.model_copy(update={"metric": metric})


@call(
    "planning.pairwise_metric_kinds",
    "segment-pairwise solvers by metric kind: mean, ratio, conversion, retention, quantile",
)
def _planning_pairwise_metric_kinds() -> Any:
    return plans(
        {
            "mean": lambda: pairwise(MEAN_BASELINE, STANDARD("mean")),
            "ratio": lambda: pairwise(
                Baseline.from_ratio(
                    mean_num=6.0, mean_den=3.0, var_num=9.0, var_den=2.0, cov_num_den=1.5
                ),
                STANDARD("ratio"),
            ),
            "ratio_mean_baseline": lambda: pairwise(MEAN_BASELINE, STANDARD("ratio")),
            "conversion": lambda: pairwise(RATE_BASELINE, STANDARD("conversion"), n=50000),
            "retention": lambda: pairwise(RATE_BASELINE, STANDARD("retention"), n=50000),
            "conversion_low_rate": lambda: pairwise(
                Baseline.from_proportion(0.02), STANDARD("conversion"), n=2_000_000
            ),
            "conversion_mean_baseline": lambda: pairwise(
                Baseline(mean=0.3, var=0.21), STANDARD("conversion"), n=50000
            ),
            "quantile": lambda: pairwise(MEAN_BASELINE, STANDARD("quantile")),
            "default_procedure": lambda: pairwise(MEAN_BASELINE, STANDARD()),
        }
    )


@call(
    "planning.pairwise_hypothesis",
    "segment-pairwise solvers by alternative, alpha, role and the order of the two lifts",
)
def _planning_pairwise_hypothesis() -> Any:
    cases: dict[str, Callable[[], Any]] = {}
    for side in ("two-sided", "greater", "less"):
        cases[f"{side}:a_above_b"] = lambda side=side: pairwise(
            MEAN_BASELINE, STANDARD("mean", alternative=side)
        )
        cases[f"{side}:a_below_b"] = lambda side=side: pairwise(
            MEAN_BASELINE, STANDARD("mean", alternative=side), r_a=0.05, r_b=0.2
        )
    for alpha in (0.01, 0.2, 1e-12, math.nextafter(1.0, 0.0), 0.0, 1.0):
        cases[f"alpha_{alpha}"] = lambda alpha=alpha: pairwise(
            MEAN_BASELINE, STANDARD("mean", alpha=alpha)
        )
    cases |= {
        "three_comparisons": lambda: pairwise(MEAN_BASELINE, STANDARD("mean", comparisons=3)),
        "secondary_of_three": lambda: pairwise(
            MEAN_BASELINE, STANDARD("mean", role="secondary", secondaries=3)
        ),
        "secondary_q_0.2": lambda: pairwise(
            MEAN_BASELINE, STANDARD("mean", role="secondary", secondaries=3, q=0.2)
        ),
        "guardrail_increase": lambda: pairwise(
            MEAN_BASELINE, STANDARD("mean", role="guardrail", preferred_direction="increase")
        ),
        "guardrail_decrease": lambda: pairwise(
            MEAN_BASELINE,
            STANDARD("mean", role="guardrail", preferred_direction="decrease"),
            r_a=0.05,
            r_b=0.2,
        ),
        "negative_lifts": lambda: pairwise(MEAN_BASELINE, STANDARD("mean"), r_a=-0.3, r_b=-0.1),
        "large_lifts": lambda: pairwise(MEAN_BASELINE, STANDARD("mean"), r_a=5.0, r_b=0.5),
    }
    return plans(cases)


@call(
    "planning.pairwise_design",
    "segment-pairwise solvers by target power, allocation, segment shares and second baseline",
)
def _planning_pairwise_design() -> Any:
    mean = STANDARD("mean")
    cases: dict[str, Callable[[], Any]] = {}
    for power in (0.8, 0.5, 0.9, 0.999, 0.06, 0.05, 0.04, 0.01):
        cases[f"power_{power}"] = lambda power=power: pairwise(
            MEAN_BASELINE, mean, design=PowerDesign(power=power)
        )
    for allocation in (0.5, 0.25, 0.9, 0.01):
        cases[f"allocation_{allocation}"] = lambda allocation=allocation: pairwise(
            MEAN_BASELINE, mean, design=PowerDesign(allocation=allocation)
        )
    for q_a, q_b in (
        (0.5, 0.5),
        (0.1, 0.9),
        (0.1, 0.1),
        (0.15, 0.05),
        (0.001, 0.4),
        (1 / 3, 1 / 3),
    ):
        cases[f"shares_{q_a:.4g}_{q_b:.4g}"] = lambda q_a=q_a, q_b=q_b: pairwise(
            MEAN_BASELINE, mean, q_a=q_a, q_b=q_b
        )
    cases |= {
        "second_baseline": lambda: pairwise(
            MEAN_BASELINE, mean, baseline_b=Baseline(mean=2.0, var=1.0)
        ),
        "second_baseline_same": lambda: pairwise(MEAN_BASELINE, mean, baseline_b=MEAN_BASELINE),
        # An odd arm split in halves leaves one unit over; the tie goes to segment A.
        "odd_size_tie_goes_to_first_segment": lambda: pairwise(
            MEAN_BASELINE, mean, baseline_b=Baseline(mean=2.0, var=1.0), n=101, q_a=0.5, q_b=0.5
        ),
        "odd_size_tie_unequal_allocation": lambda: pairwise(
            MEAN_BASELINE,
            mean,
            baseline_b=Baseline(mean=2.0, var=1.0),
            n=75,
            q_a=0.25,
            q_b=0.25,
            design=PowerDesign(allocation=0.25),
        ),
        "design_as_mapping": lambda: pairwise(MEAN_BASELINE, mean, design={"power": 0.9}),
        "baseline_as_mapping": lambda: pairwise({"mean": 1.0, "var": 2.0}, mean),
        "conversion_second_baseline": lambda: pairwise(
            RATE_BASELINE,
            STANDARD("conversion"),
            baseline_b=Baseline.from_proportion(0.1),
            n=100000,
        ),
    }
    return plans(cases)


@call(
    "planning.pairwise_adjustment",
    "segment-pairwise solvers with CUPED correlation, clustering and winsorization",
)
def _planning_pairwise_adjustment() -> Any:
    from increment import CupedCovariate

    mean = STANDARD("mean")
    clustered = STANDARD("mean", clustered=True)
    cuped = mean.model_copy(update={"decision_method": CUPED_METHOD})
    rho = Baseline(mean=1.0, var=2.0, cuped_rho=0.6)

    def multicovariate() -> Any:
        covariates = tuple(CupedCovariate(name=n, kind="continuous") for n in ("pre", "tenure"))
        method = MethodSpec(
            name="cuped_multicovariate",
            variance_reduction="cuped_multicovariate",
            covariates=covariates,
        )
        return mean.model_copy(update={"decision_method": method})

    return plans(
        {
            "rho_with_unadjusted_plan": lambda: pairwise(rho, mean),
            "rho_with_cuped_plan": lambda: pairwise(rho, cuped),
            "rho_with_cuped_sensitivity_only": lambda: pairwise(
                rho, mean.model_copy(update={"sensitivity_methods": (CUPED_METHOD,)})
            ),
            "rho_second_baseline": lambda: pairwise(
                rho, cuped, baseline_b=Baseline(mean=1.2, var=2.0, cuped_rho=0.8)
            ),
            "rho_0.99": lambda: pairwise(Baseline(mean=1.0, var=2.0, cuped_rho=0.99), cuped),
            "rho_negative": lambda: pairwise(Baseline(mean=1.0, var=2.0, cuped_rho=-0.6), cuped),
            "rho_one": lambda: pairwise(Baseline(mean=1.0, var=2.0, cuped_rho=1.0), cuped),
            "multicovariate_cuped": lambda: pairwise(rho, multicovariate()),
            "clustered": lambda: pairwise(CLUSTER_BASELINE, clustered),
            "clustered_small_budget": lambda: pairwise(CLUSTER_BASELINE, clustered, n=100),
            "clustered_two_clusters_per_cell": lambda: pairwise(
                CLUSTER_BASELINE, clustered, n=42, q_a=0.5, q_b=0.5
            ),
            "clustered_below_two_clusters": lambda: pairwise(
                CLUSTER_BASELINE, clustered, n=40, q_a=0.5, q_b=0.5
            ),
            "clustered_one_cluster": lambda: pairwise(
                CLUSTER_BASELINE, clustered, n=8, q_a=0.5, q_b=0.5
            ),
            "clustered_required_at_its_floor": lambda: pairwise(
                CLUSTER_BASELINE, clustered, r_a=5.0, n=41, q_a=0.5, q_b=0.5
            ),
            "clustered_baseline_unclustered_plan": lambda: pairwise(CLUSTER_BASELINE, mean),
            "clustered_plan_unclustered_baseline": lambda: pairwise(MEAN_BASELINE, clustered),
            "clustered_cuped": lambda: pairwise(
                Baseline(mean=1.0, var=2.0, avg_cluster_size=20.0, cuped_rho=0.6), clustered
            ),
            "clustered_size_variation": lambda: pairwise(
                Baseline(mean=1.0, var=2.0, avg_cluster_size=20.0, icc=0.05, cluster_size_cv=0.5),
                clustered,
            ),
            "clustered_second_segment_only": lambda: pairwise(
                MEAN_BASELINE, clustered, baseline_b=CLUSTER_BASELINE, n=60, q_a=0.5, q_b=0.5
            ),
            "winsor_fixed": lambda: pairwise(MEAN_BASELINE, winsorized(mean, "fixed")),
            "winsor_percentile": lambda: pairwise(MEAN_BASELINE, winsorized(mean, "percentile")),
            "winsor_percentile_one_sided": lambda: pairwise(
                MEAN_BASELINE, winsorized(STANDARD("mean", alternative="greater"), "percentile")
            ),
            "winsor_percentile_clustered": lambda: pairwise(
                CLUSTER_BASELINE, winsorized(clustered, "percentile")
            ),
            "winsor_percentile_conversion": lambda: pairwise(
                RATE_BASELINE, winsorized(STANDARD("conversion"), "percentile")
            ),
            "winsor_percentile_shifted_null": lambda: pairwise(
                MEAN_BASELINE, winsorized(STANDARD("mean", null_lift=0.01), "percentile")
            ),
            "winsor_percentile_sequential": lambda: pairwise(
                MEAN_BASELINE,
                winsorized(
                    STANDARD("mean", inference=InferenceSpec(kind="asymptotic_mean")), "percentile"
                ),
            ),
        }
    )


@call(
    "planning.pairwise_count_route",
    "conversion plans the runtime decides by counts: the per-cell floor, rate limits, forced exact",
)
def _planning_pairwise_count_route() -> Any:
    conversion = STANDARD("conversion")
    half = Baseline.from_proportion(0.5)
    clustered_rate = {
        "mean": 0.3,
        "var": 0.21,
        "avg_cluster_size": 20.0,
        "icc": 0.05,
        "metric_type": "conversion",
    }
    forced = MethodSpec(name="unadjusted", conversion_inference="finite_sample")
    return plans(
        {
            "below_floor": lambda: pairwise(RATE_BASELINE, conversion, n=5000),
            "cell_at_floor": lambda: pairwise(RATE_BASELINE, conversion, n=14266),
            "cell_one_below_floor": lambda: pairwise(RATE_BASELINE, conversion, n=14265),
            "treatment_rate_exactly_one": lambda: pairwise(half, conversion, r_a=1.0, n=50000),
            "second_rate_exactly_one": lambda: pairwise(half, conversion, r_b=1.0, n=50000),
            "treatment_rate_above_one": lambda: pairwise(half, conversion, r_a=1.5, n=50000),
            "second_rate_above_one": lambda: pairwise(half, conversion, r_b=1.5, n=50000),
            "second_baseline_rate_exactly_one": lambda: pairwise(
                RATE_BASELINE, conversion, r_b=1.0, baseline_b=half, n=50000
            ),
            "forced_finite_sample": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", conversion_inference="finite_sample"), n=50000
            ),
            "forced_finite_sample_retention": lambda: pairwise(
                RATE_BASELINE, STANDARD("retention", conversion_inference="finite_sample"), n=50000
            ),
            "forced_finite_sample_mean": lambda: pairwise(
                MEAN_BASELINE, STANDARD("mean", conversion_inference="finite_sample")
            ),
            "forced_finite_sample_mean_by_copy": lambda: pairwise(
                MEAN_BASELINE, STANDARD("mean").model_copy(update={"decision_method": forced})
            ),
            "forced_finite_sample_clustered": lambda: pairwise(
                clustered_rate,
                STANDARD("conversion", clustered=True).model_copy(
                    update={"decision_method": forced}
                ),
                n=50000,
            ),
            "forced_finite_sample_winsorized": lambda: pairwise(
                RATE_BASELINE,
                winsorized(conversion, "fixed").model_copy(update={"decision_method": forced}),
                n=50000,
            ),
            "one_sided": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", alternative="greater"), n=50000
            ),
            "alpha_0.01": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", alpha=0.01), n=50000
            ),
            "clustered_conversion": lambda: pairwise(
                clustered_rate, STANDARD("conversion", clustered=True), n=50000
            ),
            "cuped_conversion": lambda: pairwise(
                Baseline.from_proportion(0.3, cuped_rho=0.5),
                conversion.model_copy(update={"decision_method": CUPED_METHOD}),
                n=5000,
            ),
            "baseline_rate_one": lambda: pairwise({"mean": 1.0, "var": 0.0}, conversion, n=50000),
            "baseline_rate_above_one": lambda: pairwise(
                Baseline(mean=1.2, var=0.2), conversion, n=50000
            ),
            "second_baseline_rate_above_one": lambda: pairwise(
                RATE_BASELINE, conversion, baseline_b=Baseline(mean=1.2, var=0.2), n=50000
            ),
        }
    )


@call(
    "planning.pairwise_refusals",
    "segment-pairwise refusals: shares, sizes, equal lifts, shifted null, scale, sequential, fields",
)
def _planning_pairwise_refusals() -> Any:
    mean = STANDARD("mean")
    base = MEAN_BASELINE
    return plans(
        {
            "q_a_zero": lambda: pairwise(base, mean, q_a=0.0),
            "q_a_one": lambda: pairwise(base, mean, q_a=1.0),
            "q_a_negative": lambda: pairwise(base, mean, q_a=-0.1),
            "q_b_zero": lambda: pairwise(base, mean, q_b=0.0),
            "q_b_one": lambda: pairwise(base, mean, q_b=1.0),
            "q_a_nan": lambda: pairwise(base, mean, q_a=math.nan),
            "shares_sum_above_one": lambda: pairwise(base, mean, q_a=0.6, q_b=0.5),
            "shares_sum_within_tolerance": lambda: pairwise(base, mean, q_a=0.5, q_b=0.5 + 5e-10),
            "shares_sum_just_outside_tolerance": lambda: pairwise(
                base, mean, q_a=0.5, q_b=0.5 + 2e-9
            ),
            "equal_lifts": lambda: pairwise(base, mean, r_a=0.1, r_b=0.1),
            "equal_lifts_one_sided": lambda: pairwise(
                base, STANDARD("mean", alternative="greater"), r_a=0.1, r_b=0.1
            ),
            "lifts_differ_by_one_ulp": lambda: pairwise(
                base, mean, r_a=math.nextafter(0.1, 1.0), r_b=0.1
            ),
            "contrast_too_small": lambda: pairwise(base, mean, r_a=1e-300, r_b=0.0),
            "lift_at_minus_one": lambda: pairwise(base, mean, r_a=-1.0),
            "lift_below_minus_one": lambda: pairwise(base, mean, r_a=-1.5),
            "lift_nan": lambda: pairwise(base, mean, r_b=math.nan),
            "lift_infinite": lambda: pairwise(base, mean, r_a=math.inf),
            "n_too_small_for_split": lambda: pairwise(base, mean, n=5),
            "n_smallest_split": lambda: pairwise(base, mean, n=7),
            "n_zero": lambda: pairwise(base, mean, n=0),
            "n_negative": lambda: pairwise(base, mean, n=-10),
            "n_fractional": lambda: pairwise(base, mean, n=100.5),
            "n_whole_float": lambda: pairwise(base, mean, n=100.0),
            "n_boolean": lambda: pairwise(base, mean, n=True),
            "n_text": lambda: pairwise(base, mean, n="100"),
            "n_numpy_integer": lambda: pairwise(base, mean, n=np.int64(20000)),
            "n_huge": lambda: pairwise(base, mean, n=10**300),
            "shifted_null": lambda: pairwise(base, STANDARD("mean", null_lift=0.01)),
            "absolute_scale": lambda: pairwise(base, STANDARD("mean", value_scale="absolute")),
            "sequential": lambda: pairwise(
                base, STANDARD("mean", inference=InferenceSpec(kind="asymptotic_mean"))
            ),
            "sequential_always_valid": lambda: pairwise(
                base, STANDARD("mean", inference=InferenceSpec(kind="always_valid"))
            ),
            "baseline_compliance": lambda: pairwise(
                Baseline(mean=1.0, var=2.0, compliance=0.5), mean
            ),
            "baseline_trigger_rate": lambda: pairwise(
                Baseline(mean=1.0, var=2.0, trigger_rate=0.5), mean
            ),
            "second_baseline_compliance_and_trigger": lambda: pairwise(
                base, mean, baseline_b=Baseline(mean=1.0, var=2.0, compliance=0.5, trigger_rate=0.5)
            ),
            "procedure_none": lambda: pairwise(base, None),
            "procedure_mapping": lambda: pairwise(base, {"metric_type": "mean"}),
            "procedure_text": lambda: pairwise(base, "mean"),
            "baseline_none": lambda: pairwise(None, mean),
            "baseline_zero_mean": lambda: pairwise({"mean": 0.0, "var": 2.0}, mean),
            "baseline_negative_mean": lambda: pairwise({"mean": -1.0, "var": 2.0}, mean),
            "baseline_negative_mean_declared": lambda: pairwise(Baseline(mean=-1.0, var=2.0), mean),
            "baseline_zero_variance": lambda: pairwise({"mean": 1.0, "var": 0.0}, mean),
            "second_baseline_text": lambda: pairwise(base, mean, baseline_b="same"),
            "design_power_one": lambda: pairwise(base, mean, design={"power": 1.0}),
            "design_power_zero": lambda: pairwise(base, mean, design={"power": 0.0}),
            "design_allocation_one": lambda: pairwise(base, mean, design={"allocation": 1.0}),
            "design_text": lambda: pairwise(base, mean, design="default"),
        }
    )


@call(
    "planning.pairwise_float_edges",
    "segment-pairwise float edges: variance underflow, unrepresentable effects, huge sizes",
)
def _planning_pairwise_float_edges() -> Any:
    mean = STANDARD("mean")
    less = STANDARD("mean", alternative="less")
    halves = {"q_a": 0.5, "q_b": 0.5}
    return plans(
        {
            "variance_underflows": lambda: pairwise(
                Baseline(mean=1e10, var=1e-310), mean, n=100, **halves
            ),
            "variance_ratio_underflows_seed": lambda: pairwise(
                Baseline(mean=1e154, var=5e-16),
                mean,
                n=100,
                baseline_b=Baseline(mean=1e154, var=1e-17),
                design=PowerDesign(power=0.8, allocation=0.25),
                **halves,
            ),
            "effect_unrepresentable_above": lambda: pairwise(
                Baseline(mean=1e-3, var=1e6), mean, n=4, **halves
            ),
            "effect_unrepresentable_one_sided_less": lambda: pairwise(
                Baseline(mean=1e-3, var=1e6), less, r_a=0.05, r_b=0.2, n=4, **halves
            ),
            "effect_near_minus_one": lambda: pairwise(
                Baseline(mean=1.0, var=40.0), less, r_a=0.05, r_b=0.2, n=40, **halves
            ),
            "effect_large_but_representable": lambda: pairwise(
                Baseline(mean=1.0, var=4000.0), mean, n=40, **halves
            ),
            "tiny_contrast_huge_size": lambda: pairwise(
                MEAN_BASELINE, mean, r_a=1e-6, r_b=0.0, n=10**14
            ),
            "huge_variance": lambda: pairwise(Baseline(mean=1.0, var=1e300), mean),
            "variance_overflows": lambda: pairwise(
                Baseline(mean=1e-160, var=1e300), mean, n=100, **halves
            ),
            "squared_mean_underflows": lambda: pairwise(
                Baseline(mean=1e-200, var=1e300), mean, n=100, **halves
            ),
            "tiny_mean": lambda: pairwise(Baseline(mean=1e-150, var=1e-300), mean),
            "huge_mean": lambda: pairwise(Baseline(mean=1e150, var=1e300), mean),
        }
    )


# --------------------------------------------------------------------------------------
# Directed cases: one more call for a behaviour only one call saw
# --------------------------------------------------------------------------------------


@call(
    "directed.set_only_row_on_absolute_scale",
    "an exact row with no point (zero control conversions) relabelled absolute: left out, not refused",
)
def _directed_set_only_row_on_absolute_scale() -> Any:
    columns = {name: list(values) for name, values in units(900, seed=4).items()}
    for i, (arm, country) in enumerate(zip(columns["arm"], columns["country"], strict=True)):
        if country == "GB" and arm == "control":
            columns["converted"][i] = 0
    rows = segment_rows(table(columns), metrics=[CONVERTED], plan=UNCORRECTED)
    absolute = BreakoutEstimates(relabelled(rows, value_scale="absolute"))
    return {
        "set_only_rows": [
            [row.dimension_value, row.lift is None, row.excluded, row.binomial_set is not None]
            for row in rows
        ],
        "relative": answers(rows, show_input=False),
        "relabelled_absolute": answers(absolute, show_input=False),
    }


@call(
    "directed.rollout_cost_boundary",
    "a rollout cost at minus one, one float above it and one below, as a number and by name",
)
def _directed_rollout_cost_boundary() -> Any:
    rows = relative_rows(FIVE_MOMENTS, preferred_direction="increase")
    costs = {
        "minus_one": -1.0,
        "one_float_above": math.nextafter(-1.0, 0.0),
        "one_float_below": math.nextafter(-1.0, -2.0),
        "minus_0.99": -0.99,
    }
    options: dict[str, dict[str, Any]] = {}
    for name, cost in costs.items():
        options[f"number:{name}"] = {"rollout_cost": cost}
        options[f"named:{name}"] = {"rollout_cost": {"revenue": cost}}
    return answers(rows, show_input=False, heterogeneity_options={}, rollout_options=options)


@call(
    "directed.rollout_direction_in_saved_rows",
    "saved rows whose directions are decrease, neutral or disagree within one metric",
)
def _directed_rollout_direction_in_saved_rows() -> Any:
    def rows_with(*directions: str | None) -> Any:
        rows = list(relative_rows(first(FIVE_MOMENTS, len(directions))))
        return BreakoutEstimates(
            [
                row.model_copy(update={"preferred_direction": direction})
                for row, direction in zip(rows, directions, strict=True)
            ]
        )

    declared = declared_metrics()
    cases = {
        "all_increase": rows_with("increase", "increase", "increase"),
        "all_decrease": rows_with("decrease", "decrease", "decrease"),
        "all_neutral": rows_with("neutral", "neutral", "neutral"),
        "increase_and_decrease": rows_with("increase", "decrease", "increase"),
        "increase_and_undeclared": rows_with("increase", None, "increase"),
        "decrease_and_undeclared": rows_with(None, None, "decrease"),
        "undeclared": rows_with(None, None, None),
        "excluded_row_decrease": BreakoutEstimates(
            [
                *rows_with("increase", "increase"),
                segment_row("FR", None, excluded="few_units", preferred_direction="decrease"),
            ]
        ),
        "other_metric_decrease": BreakoutEstimates(
            [
                *rows_with("increase", "increase"),
                *relative_rows(TWO_MOMENTS, metric="refunds", preferred_direction="decrease"),
            ]
        ),
    }
    out: dict[str, Any] = {}
    for name, rows in cases.items():
        out[name] = {
            "without_metrics": attempt(lambda rows=rows: rollout(rows)),
            "with_cost": attempt(lambda rows=rows: rollout(rows, rollout_cost=0.05)),
            "declared_increase": attempt(
                lambda rows=rows: rollout(rows, metrics=[declared["revenue"]])
            ),
            "heterogeneity_k": attempt(
                lambda rows=rows: [row.k for row in segment_heterogeneity(rows).summary]
            ),
        }
    return out


@call(
    "directed.saved_exact_rows",
    "exact-binomial rows saved as JSON keep their counts: re-inverted at another alpha after reload",
)
def _directed_saved_exact_rows() -> Any:
    rows = segment_rows(table(units(900, seed=4)), metrics=[CONVERTED], plan=UNCORRECTED)
    restored = BreakoutEstimates(
        [BreakoutEstimate.model_validate_json(row.model_dump_json()) for row in rows]
    )

    def without_counts(row: Any) -> Any:
        return row.model_copy(update={"binomial_set": None})

    stripped = BreakoutEstimates([without_counts(row) for row in restored])
    options = {"default": {}, "alpha_0.1": {"alpha": 0.1}, "alpha_0.2": {"alpha": 0.2}}
    return {
        "rows_equal": list(rows) == list(restored),
        "restored": answers(
            restored,
            show_input=False,
            heterogeneity_options=options,
            pairs={"US-GB": pair(restored, "US", "GB")},
        ),
        "counts_removed": answers(
            stripped,
            show_input=False,
            heterogeneity_options=options,
            pairs={"US-GB": pair(stripped, "US", "GB")},
        ),
    }


@call(
    "directed.sequential_rows",
    "a second registered segmented sequential breakout, at other alphas and with a rollout cost",
)
def _directed_sequential_rows() -> Any:
    from increment.workflows import capture_sequential

    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
    )
    inference = InferenceSpec(
        kind="asymptotic_mean",
        segments={"country": ("US", "GB")},
        expected_decision_sample_size=1200,
    )
    try:
        experiment, reader = from_frame(
            panel_units(UNITS, days=6),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="day",
            design=design,
            metrics=[MetricSpec(name="revenue", type="mean", window_days=1)],
            plan=AnalysisPlan(primary="revenue", inference=inference),
            breakouts=["country"],
        )
        with reader:
            capture_sequential(experiment, reader, finalized=True, as_of=dt.date(2025, 1, 6))
            rows = run(experiment.with_views(ALL_SEGMENTS), reader, views=(ALL_SEGMENTS,)).readout(
                ALL_SEGMENTS
            )
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    fixed = relative_rows(TWO_MOMENTS)
    return {
        "segments": [row.dimension_value for row in rows],
        "sequential": answers(
            rows,
            show_input=False,
            heterogeneity_options={
                "default": {},
                "alpha_0.2": {"alpha": 0.2},
                "tau_0": {"tau_prior_scale": 0.0},
            },
            rollout_options={"default": {}, "cost_0.05": {"rollout_cost": 0.05}},
            pairs={"US-GB": pair(rows, "US", "GB"), "GB-US_alpha_0.2": pair(rows, "GB", "US", 0.2)},
        ),
        "one_sequential_row_among_fixed": answers(
            BreakoutEstimates([*fixed, rows[0].model_copy(update={"metric": "other"})]),
            show_input=False,
        ),
    }


@call(
    "directed.joint_q_power",
    "Cochran's Q power again: the exact-one shortcut on each side, equal variances at other sizes",
)
def _directed_joint_q_power() -> Any:
    out: dict[str, Any] = {}
    # With variances 0.01 the noncentrality of two segments d apart is 50 * d * d.
    for name, d in (
        ("power_just_below_one", 1.27),
        ("sqrt_noncentrality_20", 2.83),
        ("sqrt_noncentrality_35", 4.95),
        ("noncentrality_1e6", 141.5),
        ("noncentrality_5e11", 1e5),
        ("noncentrality_5e299", 1e149),
    ):
        out[f"fixed:{name}"] = attempt(lambda d=d: joint_q_power_fixed([0.0, d], [0.01, 0.01]))
        out[f"fixed:{name}:three"] = attempt(
            lambda d=d: joint_q_power_fixed([0.0, d, -d], [0.01, 0.02, 0.03], alpha=0.01)
        )
    for k in (2, 3, 8):
        for tau in (0.05, 0.3):
            out[f"random:equal:k_{k}:tau_{tau}"] = attempt(
                lambda k=k, tau=tau: joint_q_power_random(tau, [0.02] * k)
            )
            out[f"random:unequal:k_{k}:tau_{tau}"] = attempt(
                lambda k=k, tau=tau: joint_q_power_random(
                    tau, [0.02 * (1 + i) for i in range(k)], alpha=0.1
                )
            )
    out["random:equal_as_array_of_one_value"] = attempt(
        lambda: joint_q_power_random(0.3, np.full(4, 0.5))
    )
    return out


@call(
    "directed.pairwise_boundaries",
    "segment-pairwise again: share tolerance, cluster and reference floors, effects near overflow",
)
def _directed_pairwise_boundaries() -> Any:
    mean = STANDARD("mean")
    other = Baseline(mean=3.0, var=5.0)
    clusters = Baseline(mean=1.0, var=2.0, avg_cluster_size=10.0, icc=0.1)
    clustered = STANDARD("mean", clustered=True)
    strict = STANDARD("conversion", alpha=0.01)
    return plans(
        {
            "shares_sum_one_exactly": lambda: pairwise(other, mean, q_a=0.25, q_b=0.75, n=4000),
            "shares_sum_within_tolerance": lambda: pairwise(
                other, mean, q_a=0.25, q_b=0.75 + 9e-10, n=4000
            ),
            "shares_sum_outside_tolerance": lambda: pairwise(
                other, mean, q_a=0.25, q_b=0.75 + 1.5e-9, n=4000
            ),
            "shares_sum_outside_tolerance_conversion": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion"), q_a=0.5, q_b=0.5 + 1.5e-9, n=50000
            ),
            "cluster_floor_reached": lambda: pairwise(clusters, clustered, q_a=0.2, q_b=0.6, n=100),
            "cluster_floor_missed_in_first_segment": lambda: pairwise(
                clusters, clustered, q_a=0.2, q_b=0.6, n=50
            ),
            "cluster_floor_missed_in_control_arm": lambda: pairwise(
                clusters,
                clustered,
                q_a=0.5,
                q_b=0.5,
                n=80,
                design=PowerDesign(allocation=0.8),
            ),
            "cluster_floor_missed_in_second_segment": lambda: pairwise(
                clusters, clustered, baseline_b=CLUSTER_BASELINE, q_a=0.5, q_b=0.5, n=30
            ),
            "reference_floor_at_alpha_0.01": lambda: pairwise(RATE_BASELINE, strict, n=42560),
            "reference_floor_missed_at_alpha_0.01": lambda: pairwise(
                RATE_BASELINE, strict, n=42559
            ),
            "reference_floor_missed_in_control_arm": lambda: pairwise(
                RATE_BASELINE,
                STANDARD("conversion"),
                n=40000,
                design=PowerDesign(allocation=0.8),
            ),
            "retention_rate_exactly_one": lambda: pairwise(
                Baseline.from_proportion(0.8), STANDARD("retention"), r_a=0.25, n=50000
            ),
            "log_contrast_between_600_and_709": lambda: pairwise(
                Baseline(mean=1.0, var=270000.0), mean, q_a=0.5, q_b=0.5, n=40
            ),
            "log_contrast_just_above_709": lambda: pairwise(
                Baseline(mean=1.0, var=335000.0), mean, q_a=0.5, q_b=0.5, n=40
            ),
            "log_contrast_between_600_and_709_one_sided": lambda: pairwise(
                Baseline(mean=1.0, var=340000.0),
                STANDARD("mean", alternative="greater"),
                q_a=0.5,
                q_b=0.5,
                n=40,
            ),
            "shifted_null_conversion": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", null_lift=-0.01), n=50000
            ),
            "absolute_scale_conversion": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", value_scale="absolute"), n=50000
            ),
            "winsor_percentile_ratio": lambda: pairwise(
                MEAN_BASELINE, winsorized(STANDARD("ratio"), "percentile")
            ),
            "winsor_percentile_cuped": lambda: pairwise(
                Baseline(mean=1.0, var=2.0, cuped_rho=0.5),
                winsorized(mean.model_copy(update={"decision_method": CUPED_METHOD}), "percentile"),
            ),
        }
    )


@call(
    "directed.unresolved_posterior_again",
    "the unresolved-posterior warning on other rows: rescaled units, five segments beyond range",
)
def _directed_unresolved_posterior_again() -> Any:
    names = ("US", "GB", "DE")
    doubled = {
        name: (2.0 * e, 2.0 * math.sqrt(v))
        for name, e, v in zip(names, HARD_EST, HARD_VAR, strict=True)
    }
    wide = {"tau_prior_scale": 0.6}
    beyond = {name: (0.1 * i, 1e-153) for i, name in enumerate(FIVE_MOMENTS)}
    return {
        "compliance_absolute_doubled_units": answers(
            absolute_rows(doubled, estimand="compliance"),
            show_input=False,
            heterogeneity_options={
                "prior_doubled": wide,
                "prior_far_wider": {"tau_prior_scale": 2e6},
            },
            rollout_options={"prior_doubled": wide},
        ),
        "relative_five_segments_beyond_range": answers(
            relative_rows(beyond, abs_diff=1.0, abs_se=0.5),
            show_input=False,
            heterogeneity_options={"default": {}, "alpha_0.1": {"alpha": 0.1}},
        ),
    }


@call(
    "directed.contrast_open_bounds",
    "one-sided rows again: a kept bound on the wrong side, and tails at one half",
)
def _directed_contrast_open_bounds() -> Any:
    out: dict[str, Any] = {}
    for scale, build, extra in (
        ("relative", relative_rows, {}),
        ("absolute_itt", absolute_rows, {"estimand": "itt"}),
    ):
        lower = {"open_side": "lower", "moments": False, "level": 0.9}
        good = build(TWO_MOMENTS, lift_options=lower, alternative="less", **extra)
        point = good[1].lift.value
        for name, bound in (
            ("bound_below_point", point - 0.05),
            ("bound_at_point", point),
            ("bound_above_point", point + 0.05),
        ):
            lift = Estimate(value=point, ub=bound, open_side="lower", level=0.9, alpha=0.1)
            changed = good[1].model_copy(update={"lift": lift})
            out[f"{scale}:{name}"] = contrast_of(BreakoutEstimates([good[0], changed]))
        for name, tail in (
            ("tail_0.4", 0.4),
            ("tail_just_below_half", math.nextafter(0.5, 0.0)),
            ("tail_half", 0.5),
            ("tail_just_above_half", math.nextafter(0.5, 1.0)),
            ("tail_0.6", 0.6),
        ):
            for moments in (True, False):
                options = {
                    "open_side": "lower",
                    "moments": moments,
                    "level": math.fsum((1.0, -tail)),
                    "alpha": tail,
                }
                key = f"{scale}:{name}:{'with' if moments else 'without'}_moments"
                out[key] = attempt(
                    lambda options=options, build=build, extra=extra: segment_contrast(
                        build(TWO_MOMENTS, lift_options=options, alternative="less", **extra),
                        "US",
                        "GB",
                    )
                )
    return out


@call(
    "directed.pairwise_float_limits",
    "segment-pairwise float limits again: variance underflow and overflow, a squared mean of zero",
)
def _directed_pairwise_float_limits() -> Any:
    mean = STANDARD("mean")
    greater = STANDARD("mean", alternative="greater")
    shares = {"q_a": 0.2, "q_b": 0.3, "n": 1000}
    return plans(
        {
            "variance_underflows": lambda: pairwise(
                Baseline(mean=1e20, var=1e-300), mean, **shares
            ),
            "variance_underflows_one_sided": lambda: pairwise(
                Baseline(mean=1e20, var=1e-300), greater, **shares
            ),
            "variance_underflows_in_second_segment_only": lambda: pairwise(
                MEAN_BASELINE, mean, baseline_b=Baseline(mean=1e20, var=1e-300), **shares
            ),
            "variance_overflows": lambda: pairwise(Baseline(mean=1e-155, var=1e10), mean, **shares),
            "variance_overflows_one_sided": lambda: pairwise(
                Baseline(mean=1e-155, var=1e10), greater, **shares
            ),
            "squared_mean_underflows": lambda: pairwise(
                Baseline(mean=1e-170, var=1.0), mean, **shares
            ),
            "squared_mean_underflows_in_second_segment": lambda: pairwise(
                MEAN_BASELINE, mean, baseline_b=Baseline(mean=1e-170, var=1.0), **shares
            ),
            "smallest_mean_whose_square_is_positive": lambda: pairwise(
                Baseline(mean=1e-160, var=1e-300), mean, **shares
            ),
        }
    )


@call(
    "directed.result_models",
    "the result classes built directly again, with other inconsistent fields",
)
def _directed_result_models() -> Any:
    intervals = {
        "k": 3,
        "theta": np.array([0.1, 0.2, 0.3]),
        "shrink_k": np.array([0.5, 0.6, 0.7]),
        "lb": np.array([0.0, 0.1, 0.2]),
        "ub": np.array([0.2, 0.3, 0.4]),
        "level": 0.9,
        "alpha": 0.1,
    }
    decision = {
        "k": 3,
        "cost_threshold": 0.05,
        "selected": np.array([True, True, False]),
        "estimated_offset": 0.4,
        "recommendation": "no_net_benefit",
        "policy_value": -0.01,
        "policy_value_raw": 0.03,
        "selection_bias": 0.04,
        "selection_bias_share": 0.04 / 0.03,
    }
    row = {
        "metric": "orders",
        "method": "cuped",
        "method_role": "sensitivity",
        "group_id": "variant_b",
        "dimension": "device",
        "dimension_value": "mobile",
        "source": "orders",
        "scale": "absolute",
        "estimator": "shrunken",
        "shrink_k": 0.4,
        "baseline": 2.0,
    }

    def interval_model(**changes: Any) -> Any:
        return attempt(lambda: MarginalizedSegmentIntervals(**(intervals | changes)))

    def decision_model(**changes: Any) -> Any:
        return attempt(lambda: SegmentRollout(**(decision | changes)))

    def row_model(**changes: Any) -> Any:
        return attempt(lambda: SegmentEstimate(**(row | changes)))

    return {
        "intervals:valid": interval_model(),
        "intervals:level_for_another_alpha": interval_model(level=0.95),
        "intervals:alpha_negative": interval_model(alpha=-0.1, level=1.1),
        "intervals:alpha_above_one": interval_model(alpha=1.5, level=-0.5),
        "intervals:shrink_k_too_short": interval_model(shrink_k=np.array([0.5, 0.6])),
        "intervals:ub_infinite": interval_model(ub=np.array([0.2, math.inf, 0.4])),
        "intervals:lb_above_ub_in_one_segment": interval_model(lb=np.array([0.0, 0.35, 0.2])),
        "intervals:k_zero": interval_model(
            k=0, theta=np.array([]), shrink_k=np.array([]), lb=np.array([]), ub=np.array([])
        ),
        "decision:valid": decision_model(),
        "decision:selected_floats": decision_model(selected=np.array([1.0, 1.0, 0.0])),
        "decision:selected_list": decision_model(selected=[True, True, False]),
        "decision:raw_value_missing": decision_model(policy_value_raw=None),
        "decision:refuse_with_bias_only": decision_model(
            recommendation="refuse", policy_value=None, policy_value_raw=None
        ),
        "decision:no_net_benefit_without_values": decision_model(
            policy_value=None, policy_value_raw=None, selection_bias=None, selection_bias_share=None
        ),
        "decision:no_net_benefit_as_rollout": decision_model(recommendation="rollout"),
        "decision:share_with_empty_selection": decision_model(
            selected=np.array([False, False, False]), policy_value=-0.04, policy_value_raw=0.0
        ),
        "decision:share_missing_with_selection": decision_model(selection_bias_share=None),
        "row:valid": row_model(excluded=None, lift=Estimate(value=0.1, lb=0.0, ub=0.2, level=0.95)),
        "row:shrunken_withheld": row_model(excluded="estimation_failed", lift=None, shrink_k=None),
        "row:no_lift_no_reason": row_model(excluded=None, lift=None),
        "row:lift_and_reason": row_model(excluded="zero_variance", lift=Estimate(value=0.1)),
        "row:unknown_estimator": row_model(
            estimator="pooled", excluded=None, lift=Estimate(value=0.1)
        ),
        "row:require_lift_when_withheld": attempt(
            lambda: SegmentEstimate(**row, excluded="estimation_failed", lift=None).require_lift()
        ),
    }


@call(
    "directed.pairwise_refusals_on_other_plans",
    "the segment-pairwise refusals again, on ratio, retention, one-sided and clustered plans",
)
def _directed_pairwise_refusals_on_other_plans() -> Any:
    from increment import CupedCovariate

    base = Baseline(mean=2.0, var=3.0)
    ratio = STANDARD("ratio")
    retention = STANDARD("retention")
    conversion = STANDARD("conversion")
    clustered = STANDARD("ratio", clustered=True)
    forced = MethodSpec(name="unadjusted", conversion_inference="finite_sample")

    def multicovariate() -> Any:
        covariates = tuple(
            CupedCovariate(name=n, kind="continuous") for n in ("pre", "age", "tier")
        )
        method = MethodSpec(
            name="cuped_multicovariate",
            variance_reduction="cuped_multicovariate",
            covariates=covariates,
        )
        return ratio.model_copy(update={"decision_method": method})

    return plans(
        {
            "q_a_above_one": lambda: pairwise(base, ratio, q_a=1.2),
            "q_b_negative": lambda: pairwise(base, ratio, q_b=-0.2),
            "wrong_side_greater": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", alternative="greater"), r_a=0.0, r_b=0.1
            ),
            "wrong_side_less": lambda: pairwise(
                RATE_BASELINE, STANDARD("conversion", alternative="less"), r_a=0.1, r_b=0.0
            ),
            "equal_lifts": lambda: pairwise(RATE_BASELINE, conversion, r_a=-0.2, r_b=-0.2),
            "lift_below_minus_one": lambda: pairwise(base, ratio, r_b=-2.0),
            "second_baseline_trigger_rate": lambda: pairwise(
                base, ratio, baseline_b={"mean": 2.0, "var": 3.0, "trigger_rate": 0.4}
            ),
            "sequential_one_sided": lambda: pairwise(
                base,
                STANDARD(
                    "mean",
                    alternative="greater",
                    inference=InferenceSpec(kind="asymptotic_mean"),
                ),
            ),
            "n_infinite": lambda: pairwise(base, ratio, n=math.inf),
            "n_none": lambda: pairwise(base, ratio, n=None),
            "multicovariate_cuped": lambda: pairwise(base, multicovariate()),
            "quantile_one_sided": lambda: pairwise(base, STANDARD("quantile"), r_a=0.0, r_b=0.1),
            "retention_rate_above_one": lambda: pairwise(
                Baseline.from_proportion(0.9), retention, r_b=0.2, n=50000
            ),
            "retention_baseline_above_one": lambda: pairwise(
                Baseline(mean=1.5, var=0.2), retention, n=50000
            ),
            "forced_finite_sample_ratio": lambda: pairwise(
                base, ratio.model_copy(update={"decision_method": forced})
            ),
            "forced_finite_sample_winsorized_retention": lambda: pairwise(
                RATE_BASELINE,
                winsorized(retention, "fixed").model_copy(update={"decision_method": forced}),
                n=50000,
            ),
            "clustered_cuped": lambda: pairwise(
                Baseline(mean=2.0, var=3.0, avg_cluster_size=8.0, cuped_rho=0.3), clustered
            ),
            "cluster_baseline_on_unit_plan": lambda: pairwise(CLUSTER_BASELINE, ratio),
            "cluster_plan_on_unit_baseline": lambda: pairwise(base, clustered),
            "cuped_rho_minus_one": lambda: pairwise(
                Baseline(mean=2.0, var=3.0, cuped_rho=-1.0), ratio
            ),
            "baseline_mean_negative": lambda: pairwise({"mean": -2.0, "var": 3.0}, ratio),
            "procedure_empty_mapping": lambda: pairwise(base, {}),
        }
    )


@call(
    "directed.array_guards",
    "input guards of the array functions again, each on other values",
)
def _directed_array_guards() -> Any:
    out: dict[str, Any] = {}
    for name, args in (
        ("var_a_zero", (0.0, 0.0, -0.3, 0.2)),
        ("var_a_infinite", (0.0, math.inf, -0.3, 0.2)),
        ("var_b_negative", (0.0, 0.2, -0.3, -0.2)),
        ("var_b_infinite", (0.0, 0.2, -0.3, math.inf)),
        ("est_a_infinite", (-math.inf, 0.2, -0.3, 0.2)),
        ("est_b_nan", (0.0, 0.2, math.nan, 0.2)),
        ("difference_overflows", (1.7e308, 1.0, -1.7e308, 1.0)),
        ("interval_overflows", (1.7e308, 1e306, 0.0, 1e306)),
        ("variance_sum_overflows", (0.0, 1.7e308, 0.0, 1.7e308)),
    ):
        out[f"contrast:{name}"] = attempt(lambda a=args: pairwise_contrast_arrays(*a))
    for count in (2, 6):
        out[f"hksj:identical:k_{count}"] = attempt(
            lambda k=count: hksj_pooled_mean([-0.4] * k, [0.05 * (i + 1) for i in range(k)], 0.1)
        )
    for name, cost in (("nan", math.nan), ("infinite", math.inf)):
        out[f"rollout:cost_{name}:k_2"] = attempt(
            lambda c=cost: segment_rollout([0.3, -0.1], [0.02, 0.03], cost_threshold=c)
        )
    out["joint_q_fixed:lengths_differ"] = attempt(
        lambda: joint_q_power_fixed([0.0, 0.1], [0.01, 0.02, 0.03], alpha=0.1)
    )
    out["joint_q_fixed:theta_infinite"] = attempt(
        lambda: joint_q_power_fixed([0.0, 0.1, -math.inf], [0.01, 0.02, 0.03])
    )
    out["joint_q_random:tau_negative_equal_variances"] = attempt(
        lambda: joint_q_power_random(-1e-9, [0.02, 0.02])
    )
    return out


@call(
    "directed.small_alpha",
    "where a small alpha stops: the pooled interval's range, and an exact interval's tail",
)
def _directed_small_alpha() -> Any:
    def at(*values: float) -> dict[str, Any]:
        return {f"alpha_{value}": {"alpha": value} for value in values}

    three = segment_rows(table(units(900, seed=4)), metrics=[CONVERTED], plan=UNCORRECTED)
    six = segment_rows(table(SIX), metrics=[CONVERTED], plan=UNCORRECTED)
    out: dict[str, Any] = {}
    # The pooled interval is cut from a t law with k - 1 degrees of freedom, then expm1.
    for name, rows, options in (
        ("two_segments", relative_rows(TWO_MOMENTS), at(1e-3, 1e-4, 1e-5, 1e-6)),
        ("two_segments_absolute", absolute_rows(TWO_MOMENTS), at(1e-3, 1e-5, 1e-12)),
        ("five_segments", relative_rows(FIVE_MOMENTS), at(1e-8, 1e-12, 1e-17, 1e-30)),
        ("exact_three_segments", three, at(1e-7, 1e-8)),
        ("exact_six_segments", six, at(1e-6, 1e-7, 1e-8, 1e-9)),
    ):
        for key, option in options.items():
            out[f"{name}:{key}"] = attempt(
                lambda rows=rows, option=option: heterogeneity(rows, **option)
            )
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
