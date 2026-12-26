"""Numeric snapshot of the public behaviour of observational adjustment in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/observational_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python observational_old.py write <path.json>   record every call's public output
    python observational_old.py compare <path>      recompute and print every difference; exit 1 if any
    python observational_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

An observational comparison is an ``Observational`` design (an ``AdjustmentSet`` and an
``IdentificationGate``) read with the IPTW, AIPW or DML method, and
``estimators.confounding_sensitivity`` on its conversion rows. Only public entry points are
imported: ``increment``, ``increment.estimators``, ``increment.workflows``,
``increment.artifacts`` and ``increment.evidence``. Inputs are literal or seeded; the
warehouse is an in-memory DuckDB database and the only files are definitions and exported
moments in a temporary directory.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from increment import (
    AdjustmentSet,
    AnalysisPlan,
    ExperimentMetric,
    IdentificationGate,
    InferenceSpec,
    Method,
    MetricSpec,
    Observational,
    Randomized,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import (
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimators import (
    FixedCountOrder,
    MixturePrior,
    Normal,
    RelativeLiftPrior,
    StudentTPrior,
    SwitchbackAssignment,
    SwitchbackWindow,
    confounding_sensitivity,
)
from increment.evidence import BreakoutIdentity
from increment.workflows import export_moments, health_check, planning_baseline, srm, unit_counts

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Inputs: per-unit rows. The first four are the guide's and the reference page's own data.
# --------------------------------------------------------------------------------------


def guide_units() -> pl.DataFrame:
    """The guide's simulated opt-in treatment and revenue (4,000 units)."""
    rng = np.random.default_rng(7)
    n = 4_000
    tenure_days = rng.gamma(shape=4.0, scale=90.0, size=n)
    plan_tier_rank = rng.integers(0, 3, size=n).astype(float)
    logit = -1.2 + 0.004 * (tenure_days - 360) + 0.5 * (plan_tier_rank - 1)
    treated = rng.random(n) < 1 / (1 + np.exp(-logit))
    base = 20 + 0.02 * tenure_days + 4.0 * plan_tier_rank
    revenue = base * np.where(treated, 1.05, 1.0) + rng.normal(0, 4, size=n)
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": np.where(treated, "opted_in", "control"),
            "revenue": revenue,
            "tenure_days": tenure_days,
            "plan_tier_rank": plan_tier_rank,
        }
    )


GUIDE_COVARIATES = ("tenure_days", "plan_tier_rank")


def near_zero_units() -> pl.DataFrame:
    """The reference page's near-zero-baseline data (800 units)."""
    rng2 = np.random.default_rng(21)
    m = 800
    x = rng2.normal(0.0, 1.0, m)
    opted = rng2.random(m) < 1 / (1 + np.exp(-0.5 * x))
    net_delta = 0.05 * x + 0.02 * opted + rng2.normal(0, 1, m)
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(m)],
            "variant": np.where(opted, "opted_in", "control"),
            "net_delta": net_delta,
            "x": x,
        }
    )


def geo_units() -> pl.DataFrame:
    """The reference page's clustered rollout (80 geos of 25 users)."""
    geo_rng = np.random.default_rng(7)
    k, m = 40, 25
    geo_z = geo_rng.normal(0.0, 1.0, 2 * k)
    rolled_out = geo_rng.random(2 * k) < 1 / (1 + np.exp(-0.8 * geo_z))
    geo_effect = geo_rng.normal(0.0, 2.0, 2 * k)
    geo = np.repeat(np.arange(2 * k), m)
    return pl.DataFrame(
        {
            "user_id": [f"gu{i}" for i in range(2 * k * m)],
            "variant": np.where(rolled_out[geo], "rollout", "control"),
            "revenue": 20 + 2.0 * geo_z[geo] + geo_effect[geo] + geo_rng.normal(0, 4, 2 * k * m),
            "geo_z": geo_z[geo],
            "geo_id": [f"geo{j}" for j in geo],
        }
    )


def conversion_units() -> pl.DataFrame:
    """The reference page's conversion data for the omitted-confounder example (4,000 units)."""
    conversion_rng = np.random.default_rng(20261013)
    conversion_n = 4_000
    segments = conversion_rng.integers(0, 2, size=conversion_n)
    converted_treatment = conversion_rng.random(conversion_n) < np.where(segments == 0, 0.3, 0.7)
    risk = np.array([[0.08, 0.20], [0.30, 0.45]])[converted_treatment.astype(int), segments]
    return pl.DataFrame(
        {
            "unit": np.arange(conversion_n),
            "arm": np.where(converted_treatment, "treatment", "control"),
            "segment": segments,
            "converted": (conversion_rng.random(conversion_n) < risk).astype(int),
        }
    )


TIERS = ("basic", "plus", "pro")


def cohort(
    n: int = 400,
    seed: int = 1,
    *,
    arms: Sequence[str] = ("control", "treatment"),
    effect: float = 0.05,
    strength: float = 0.8,
    geos: int = 50,
) -> pl.DataFrame:
    """Self-selected arms: tenure and tier raise both uptake and every outcome.

    One row per unit with a mean outcome (``revenue``), a binary one (``converted``), a ratio's
    two components (``orders`` over ``sessions``) and numeric, integer, boolean and string
    covariates. ``geo`` is a dependence cluster that spans arms. ``strength`` scales how hard
    tenure drives the choice of arm.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.normal(0.0, 1.0, n)
    rank = rng.integers(0, 3, n)
    k = len(arms)
    logits = np.stack(
        [np.zeros(n)]
        + [strength * tenure * (0.5 + 0.3 * j) + 0.3 * (rank - 1) - 0.2 * j for j in range(1, k)],
        axis=1,
    )
    shares = np.exp(logits)
    shares /= shares.sum(axis=1, keepdims=True)
    arm = (rng.random(n)[:, None] > shares.cumsum(axis=1)).sum(axis=1).clip(0, k - 1)
    revenue = (20 + 2 * tenure + 1.5 * rank) * (1 + effect * arm) + rng.normal(0, 2, n)
    rate = 1 / (1 + np.exp(-(-1 + 0.6 * tenure + 0.3 * rank + 0.4 * arm)))
    sessions = rng.integers(1, 6, n)
    return pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(n)],
            "variant": np.asarray(arms)[arm],
            "revenue": revenue,
            "converted": (rng.random(n) < rate).astype(np.int64),
            "orders": rng.binomial(sessions, 0.3 + 0.05 * arm).astype(np.int64),
            "sessions": sessions.astype(np.int64),
            "tenure": tenure,
            "plan_rank": rank.astype(np.int64),
            "tier": np.asarray(TIERS)[rank],
            "is_new": tenure < 0,
            "geo": [f"g{i % geos:02d}" for i in range(n)],
        }
    )


def rollout(
    geos: int = 60,
    per_geo: int = 8,
    seed: int = 5,
    *,
    arms: Sequence[str] = ("control", "treatment"),
    lean: float = 0.3,
) -> pl.DataFrame:
    """A rollout by whole geos: every cluster holds one arm, chosen by its covariate."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, geos)
    k = len(arms)
    # Equal numbers of geos per arm; higher z leans toward later arms without deciding it.
    order = np.argsort(np.argsort(lean * z + rng.normal(0, 1.0, geos)))
    geo_arm = (order * k) // geos
    shock = rng.normal(0.0, 1.5, geos)
    geo = np.repeat(np.arange(geos), per_geo)
    n = geos * per_geo
    revenue = 20 + 2 * z[geo] + shock[geo] + 1.0 * geo_arm[geo] + rng.normal(0, 3, n)
    rate = 1 / (1 + np.exp(-(-0.5 + 0.5 * z[geo] + 0.3 * geo_arm[geo])))
    sessions = rng.integers(1, 6, n)
    return pl.DataFrame(
        {
            "user_id": [f"r{i:04d}" for i in range(n)],
            "variant": np.asarray(arms)[geo_arm[geo]],
            "revenue": revenue,
            "converted": (rng.random(n) < rate).astype(np.int64),
            "orders": rng.binomial(sessions, 0.4).astype(np.int64),
            "sessions": sessions.astype(np.int64),
            "tenure": z[geo] + rng.normal(0, 0.5, n),
            "geo_z": z[geo],
            "geo": [f"geo{j:03d}" for j in geo],
        }
    )


def with_nulls(
    frame: pl.DataFrame, column: str, every: int, *, offset: int = 0, value: Any = None
) -> pl.DataFrame:
    """``frame`` with ``column`` set to ``value`` (null by default) on every ``every``-th row."""
    index = pl.int_range(pl.len())
    hit = (index % every) == offset
    return frame.with_columns(
        pl.when(hit)
        .then(pl.lit(value, dtype=frame.schema[column]))
        .otherwise(pl.col(column))
        .alias(column)
    )


def shuffled(frame: pl.DataFrame, seed: int = 11) -> pl.DataFrame:
    """The same rows in another order."""
    order = np.random.default_rng(seed).permutation(frame.height)
    return frame[order.tolist()]


# --------------------------------------------------------------------------------------
# Learners a user can supply: plain objects with ``fit(X, d)`` and ``predict(X)``.
# --------------------------------------------------------------------------------------


def _augmented(X: np.ndarray) -> np.ndarray:
    """An intercept, each column with NaN as 0 and each column's NaN indicator."""
    X = np.asarray(X, dtype=float)
    missing = np.isnan(X)
    return np.column_stack([np.ones(len(X)), np.where(missing, 0.0, X), missing.astype(float)])


class NanLogit:
    """A ridge logistic regression that accepts NaN (fixed Newton steps; deterministic)."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        design = _augmented(X)
        beta = np.zeros(design.shape[1])
        penalty = 1e-3 * np.eye(design.shape[1])
        for _ in range(25):
            p = 1 / (1 + np.exp(-(design @ beta)))
            weight = p * (1 - p)
            step = np.linalg.solve(
                design.T @ (design * weight[:, None]) + penalty, design.T @ (d - p) - penalty @ beta
            )
            beta = beta + step
        self.beta = beta

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(_augmented(X) @ self.beta)))


class NanRidge:
    """A ridge linear regression that accepts NaN."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        design = _augmented(X)
        self.beta = np.linalg.solve(
            design.T @ design + 1e-3 * np.eye(design.shape[1]), design.T @ np.asarray(d, float)
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _augmented(X) @ self.beta


class Constant:
    """Predicts the training mean of its label everywhere."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        self.level = float(np.mean(d))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.level)


class Memorizer:
    """Memorizes its training rows: a propensity of 0.97 for a seen treated row, 0.03 for a
    seen control row and the training mean elsewhere (the guide's overfitting IPTW learner)."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        self.seen = {
            tuple(row): float(label) for row, label in zip(np.asarray(X).tolist(), d, strict=True)
        }
        self.level = float(np.mean(d))

    def predict(self, X: np.ndarray) -> np.ndarray:
        values = [self.seen.get(tuple(row)) for row in np.asarray(X).tolist()]
        return np.array([self.level if v is None else 0.03 + 0.94 * v for v in values])


class RaisesOnNan:
    """Refuses NaN at fit time, as most learners do."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        if np.isnan(np.asarray(X, dtype=float)).any():
            raise ValueError("NaN in X")
        self.level = float(np.mean(d))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.level)


class RaisesAlways:
    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        raise RuntimeError("cannot fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise RuntimeError("cannot predict")


class NanOut(Constant):
    """Fits, then predicts NaN wherever a row holds NaN (or everywhere with ``always``)."""

    always = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), self.level)
        if self.always:
            out[:] = np.nan
        else:
            out[np.isnan(np.asarray(X, dtype=float)).any(axis=1)] = np.nan
        return out


class NanAlways(NanOut):
    always = True


class WrongShape(Constant):
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 2), self.level)


class WrongLength(Constant):
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X) + 1, self.level)


class OutOfRange(Constant):
    """A 'propensity' outside [0, 1]."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), 1.5)


class Saturated(Constant):
    """A propensity of exactly 0 or 1: the row's own first covariate decides."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float)[:, 0] > 0).astype(float)


class Ones(Constant):
    """A propensity of exactly one for every unit."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X))


class RaisesOnEmptyColumn(NanLogit):
    """Accepts NaN, but not a training column that is NaN on every row."""

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        if np.isnan(np.asarray(X, dtype=float)).all(axis=0).any():
            raise ValueError("a training column holds no value")
        super().fit(X, d)


class NanOnEmptyRow(NanLogit):
    """Accepts NaN, but answers NaN for a row that holds no value at all."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = super().predict(X)
        out[np.isnan(np.asarray(X, dtype=float)).all(axis=1)] = np.nan
        return out


# Every learner instance the recording learners make, in order; a call clears it first.
FIT_LOG: list[dict[str, Any]] = []


class Recorded:
    """Logs each instance, the rows it is fitted on and the rows it scores.

    A learner factory must be importable by name (a closure is refused), so the log is this
    module's own list.
    """

    role = ""
    inner: Callable[[], Any] = Constant

    def __init__(self) -> None:
        self.model = type(self).inner()
        self.index = sum(
            1 for entry in FIT_LOG if entry["event"] == "made" and entry["role"] == self.role
        )
        FIT_LOG.append({"event": "made", "role": self.role, "index": self.index})

    def fit(self, X: np.ndarray, d: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        FIT_LOG.append(
            {
                "event": "fit",
                "role": self.role,
                "index": self.index,
                "rows": int(X.shape[0]),
                "columns": int(X.shape[1]),
                "label_sum": float(np.sum(d)),
                "first_column_sum": float(np.nansum(X[:, 0])),
                "nan_cells": int(np.isnan(X).sum()),
            }
        )
        self.model.fit(X, d)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        FIT_LOG.append(
            {
                "event": "predict",
                "role": self.role,
                "index": self.index,
                "rows": int(X.shape[0]),
                "first_column_sum": float(np.nansum(X[:, 0])),
            }
        )
        return self.model.predict(X)


class RecordedPropensity(Recorded):
    role = "propensity"
    inner = NanLogit


class RecordedOutcome(Recorded):
    role = "outcome"
    inner = NanRidge


# --------------------------------------------------------------------------------------
# Reading: what a user reads after binding an observational comparison.
# --------------------------------------------------------------------------------------


def observational(
    covariates: Sequence[str] = ("tenure",),
    *,
    control_group: str = "control",
    missing: str = "refuse",
    **gate: Any,
) -> Observational:
    """The design: an adjustment set, and a gate when any of its options is given."""
    adjustment = AdjustmentSet(covariates=tuple(covariates), missing=missing)
    if not gate:
        return Observational(control_group=control_group, adjustment=adjustment)
    return Observational(
        control_group=control_group, adjustment=adjustment, gate=IdentificationGate(**gate)
    )


def reading(row: Any) -> dict[str, Any]:
    """One readout row: its fields and the decision a user reads off it."""
    return {
        "row": row,
        "p_value": attempt(row.p_value),
        "stat_sig": attempt(row.stat_sig),
        "rejection_side": attempt(row.rejection_side),
    }


def posterior(row: Any) -> dict[str, Any]:
    """The posterior summaries a row answers, or refuses."""
    return {
        "chance_to_beat": attempt(row.chance_to_beat),
        "prob_favorable": attempt(row.prob_favorable),
        "prob_beyond_0.01": attempt(lambda: row.prob_beyond(0.01)),
        "prob_within_0.05": attempt(lambda: row.prob_within(0.05)),
        "risk_if_shipped": attempt(row.risk_if_shipped),
    }


def supplies_learner(run_options: Mapping[str, Any] | None) -> bool:
    """Whether a run's methods carry a user-supplied learner."""
    options = dict(run_options or {})
    methods = [options.get("decision_method"), *options.get("sensitivity_methods", ())]
    return any(
        getattr(chosen, "propensity_learner", None) is not None
        or getattr(chosen, "outcome_learner", None) is not None
        for chosen in methods
    )


def read(
    experiment: Any,
    reader: Any,
    *,
    run_options: Mapping[str, Any] | None = None,
    backend: str | None = None,
    metadata: bool = False,
    sensitivity: Sequence[float] | None = None,
    posteriors: bool = False,
    then: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the comparison and record its rows, effects and decisions.

    ``backend`` adds the readout table in that dataframe library, ``metadata`` the readout's
    metadata, ``sensitivity`` the omitted-confounder reading of every row at each threshold
    risk ratio and ``posteriors`` every row's posterior summaries. ``then(experiment, reader)``
    adds whatever else the call reads while the reader is open.
    """
    out: dict[str, Any] = {}
    with reader:
        try:
            result = run(experiment, reader, **dict(run_options or {}))
        except Exception as error:
            out["run"] = {"$raised": raised(error)}
        else:
            out["rows"] = attempt(lambda: [reading(row) for row in result.readout()])
            out["effects"] = attempt(lambda: result.effects)
            out["decisions"] = attempt(lambda: result.decisions)
            if supplies_learner(run_options):
                # A cell's identity hash covers the learner object and changes on every run.
                for cell in out["decisions"].get("cells", []):
                    cell.pop("identity_hash", None)
            if metadata:
                out["metadata"] = attempt(lambda: result.metadata)
            if backend is not None:
                out["readout"] = attempt(lambda: result.readout().to_frame(backend=backend))
            if sensitivity is not None:
                out["sensitivity"] = attempt(
                    lambda: [
                        {
                            f"threshold={threshold!r}": attempt(
                                lambda r=row, t=threshold: confounding_sensitivity(
                                    r, threshold_risk_ratio=t
                                )
                            )
                            for threshold in sensitivity
                        }
                        for row in result.readout()
                    ]
                )
            if posteriors:
                out["posterior"] = attempt(lambda: [posterior(row) for row in result.readout()])
        if then is not None:
            out["then"] = attempt(lambda: then(experiment, reader))
    return out


def analyze(
    frame: Any,
    *,
    design: Observational | None = None,
    metrics: Any = None,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> dict[str, Any]:
    """Bind per-unit rows as a summary (unless ``shape`` says otherwise) and read them."""
    options = {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "metrics": {"revenue": "mean"} if metrics is None else metrics,
        "design": observational() if design is None else design,
        **binding,
    }
    try:
        experiment, reader = from_frame(frame, **options)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


MEAN = [MetricSpec(name="revenue", type="mean")]
CONVERSION = [MetricSpec(name="converted", type="conversion")]
RATIO = [MetricSpec(name="order_rate", type="ratio", numerator="orders", denominator="sessions")]
METRIC_KINDS = {"mean": MEAN, "conversion": CONVERSION, "ratio": RATIO}
ADJUSTED = ("iptw", "aipw", "dml")


def method(name: str, **options: Any) -> Method:
    return Method(name=name, **options)


def by(name: str, *sensitivity: str, **options: Any) -> dict[str, Any]:
    """Run options choosing the decision method and any sensitivity methods by name."""
    chosen: dict[str, Any] = {"decision_method": method(name, **options)}
    if sensitivity:
        chosen["sensitivity_methods"] = [method(other) for other in sensitivity]
    return chosen


# --------------------------------------------------------------------------------------
# guide.*: every example of the guide and the reference page, as written there
# --------------------------------------------------------------------------------------


@call("guide.adjustment_set", "the guide's first example: default IPTW on simulated opt-in revenue")
def _() -> Any:
    experiment, reader = from_frame(
        guide_units(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"revenue": "mean"},
        design=Observational(
            control_group="control",
            adjustment=AdjustmentSet(covariates=("tenure_days", "plan_tier_rank")),
        ),
    )
    return read(experiment, reader, backend="polars", metadata=True)


@call("guide.gate_trim", "the guide's opt-in trim at min_propensity=0.05 on its seeded data")
def _() -> Any:
    return analyze(
        guide_units(),
        design=observational(GUIDE_COVARIATES, overlap="trim", min_propensity=0.05),
    )


@call("guide.methods", "the guide's data under each decision method it names, one run each")
def _() -> Any:
    return {
        name: analyze(
            guide_units(),
            design=observational(GUIDE_COVARIATES),
            reading={"run_options": {"decision_method": Method(name=name)}},
        )
        for name in ("iptw", "aipw", "dml", "unadjusted")
    }


@call("guide.near_zero_absolute", "the reference page's additive effect near a zero baseline")
def _() -> Any:
    experiment, reader = from_frame(
        near_zero_units(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"net_delta": "mean"},
        design=Observational(
            control_group="control",
            adjustment=AdjustmentSet(covariates=("x",)),
        ),
    )
    return read(experiment, reader, run_options={"value_scale": {"net_delta": "absolute"}})


@call("guide.near_zero_relative", "the same near-zero baseline read on the default relative scale")
def _() -> Any:
    return {
        name: analyze(
            near_zero_units(),
            metrics={"net_delta": "mean"},
            design=observational(("x",)),
            reading={"run_options": by(name)},
        )
        for name in ADJUSTED
    }


@call(
    "guide.clustered_rollout", "the reference page's clustered rollout: 80 geos, Normal reference"
)
def _() -> Any:
    experiment, reader = from_frame(
        geo_units(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"revenue": "mean"},
        cluster="geo_id",
        design=Observational(
            control_group="control",
            adjustment=AdjustmentSet(covariates=("geo_z",)),
        ),
    )
    return read(experiment, reader, metadata=True)


@call(
    "guide.sensitivity",
    "the reference page's omitted-confounder example: IPTW and AIPW rows at 1.05",
)
def _() -> Any:
    experiment, reader = from_frame(
        conversion_units(),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="converted", type="conversion")],
        design=Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("segment",))
        ),
    )
    out: dict[str, Any] = {}
    with reader:
        conversion_rows = run(
            experiment,
            reader,
            decision_method=Method(name="iptw"),
            sensitivity_methods=[Method(name="aipw")],
        ).readout()
        out["rows"] = attempt(lambda: [reading(row) for row in conversion_rows])
        out["sensitivity"] = [
            attempt(lambda r=row: confounding_sensitivity(r, threshold_risk_ratio=1.05))
            for row in conversion_rows
        ]
        out["dumped"] = [
            attempt(
                lambda r=row: confounding_sensitivity(r, threshold_risk_ratio=1.05).model_dump()
            )
            for row in conversion_rows
        ]
    return out


# --------------------------------------------------------------------------------------
# method.*: each method on each metric kind, two and three arms, both reporting scales
# --------------------------------------------------------------------------------------

THREE = ("control", "treat_a", "treat_b")

for _kind, _metrics in METRIC_KINDS.items():
    for _name in (*ADJUSTED, "unadjusted"):
        call(
            f"method.{_name}.{_kind}",
            f"{_name} as the decision method on a {_kind} metric, two arms",
        )(lambda m=_metrics, n=_name: analyze(cohort(), metrics=m, reading={"run_options": by(n)}))
        call(
            f"method.{_name}.{_kind}.three_arms",
            f"{_name} on a {_kind} metric with two treatments sharing one control",
        )(
            lambda m=_metrics, n=_name: analyze(
                cohort(600, 2, arms=THREE), metrics=m, reading={"run_options": by(n)}
            )
        )

for _kind in ("mean", "conversion"):
    call(
        f"method.all.{_kind}",
        f"AIPW deciding with DML, IPTW and unadjusted as sensitivity methods on a {_kind} metric",
    )(
        lambda k=_kind: analyze(
            cohort(),
            metrics=METRIC_KINDS[k],
            design=observational(("tenure", "tier")),
            reading={"run_options": by("aipw", "dml", "iptw", "unadjusted"), "metadata": True},
        )
    )
    for _name in ADJUSTED:
        call(
            f"method.{_name}.{_kind}.absolute",
            f"{_name} on a {_kind} metric reported in the metric's own units",
        )(
            lambda k=_kind, n=_name: analyze(
                cohort(),
                metrics=METRIC_KINDS[k],
                reading={
                    "run_options": {**by(n), "value_scale": {METRIC_KINDS[k][0].name: "absolute"}}
                },
            )
        )

call(
    "method.absolute.three_arms", "every adjusted method on the absolute scale with two treatments"
)(
    lambda: {
        name: analyze(
            cohort(600, 2, arms=THREE),
            reading={"run_options": {**by(name), "value_scale": {"revenue": "absolute"}}},
        )
        for name in ADJUSTED
    }
)


@call("method.default", "no method named: an observational design defaults to IPTW")
def _() -> Any:
    return analyze(cohort())


@call("method.declared_on_metric", "decision and sensitivity methods declared on the MetricSpec")
def _() -> Any:
    spec = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=Method(name="dml"),
        sensitivity_methods=(Method(name="aipw"), Method(name="unadjusted")),
    )
    return analyze(cohort(), metrics=[spec])


@call(
    "method.sensitivity_only_unadjusted", "IPTW deciding with the confounded comparison beside it"
)
def _() -> Any:
    return analyze(cohort(), reading={"run_options": by("iptw", "unadjusted")})


@call("method.unadjusted_decides", "unadjusted named as the decision with IPTW as sensitivity")
def _() -> Any:
    return analyze(cohort(), reading={"run_options": by("unadjusted", "iptw")})


@call(
    "method.names", "method names an observational design does not have, and unadjusted spellings"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for label, build in {
        "naive": lambda: Method(name="naive"),
        "unadjusted_factory": lambda: Method.unadjusted(),
        "unadjusted_named_iptw": lambda: Method.unadjusted(name="iptw"),
        "cuped": lambda: Method.cuped(covariates="tenure"),
        "psm": lambda: Method(name="psm"),
        "IPTW_uppercase": lambda: Method(name="IPTW"),
        "empty": lambda: Method(name=""),
    }.items():
        try:
            chosen = build()
        except Exception as error:
            out[label] = {"method": {"$raised": raised(error)}}
            continue
        out[label] = analyze(cohort(), reading={"run_options": {"decision_method": chosen}})
    return out


@call(
    "method.construction",
    "Method fields that an adjustment name accepts or refuses at construction",
)
def _() -> Any:
    builds: dict[str, Callable[[], Any]] = {
        "iptw_outcome_learner": lambda: Method(name="iptw", outcome_learner=NanRidge),
        "iptw_folds": lambda: Method(name="iptw", folds=5),
        "iptw_propensity_learner": lambda: Method(name="iptw", propensity_learner=NanLogit),
        "aipw_both_learners": lambda: Method(
            name="aipw", propensity_learner=NanLogit, outcome_learner=NanRidge, folds=3
        ),
        "dml_variance_reduction": lambda: Method(name="dml", variance_reduction="cuped"),
        "aipw_covariates": lambda: Method(name="aipw", covariates=("tenure",)),
        "aipw_finite_sample": lambda: Method(name="aipw", conversion_inference="finite_sample"),
        "folds_text": lambda: Method(name="aipw", folds="three"),
        "folds_float": lambda: Method(name="aipw", folds=2.5),
        "folds_true": lambda: Method(name="aipw", folds=True),
        "learner_not_callable": lambda: Method(name="aipw", propensity_learner=3),
        "unknown_field": lambda: Method(name="aipw", depth=2),
    }
    out: dict[str, Any] = {}
    for label, build in builds.items():
        made = attempt(
            lambda b=build: {
                k: v
                for k, v in b().model_dump().items()
                if k not in ("propensity_learner", "outcome_learner")
            }
        )
        out[label] = made
    return out


@call(
    "method.variance_reduction",
    "an adjustment method carrying a variance reduction is refused at run",
)
def _() -> Any:
    return {
        name: analyze(
            cohort(),
            reading={
                "run_options": {"decision_method": Method(name=name, variance_reduction="cuped")}
            },
        )
        for name in ADJUSTED
    }


# ---- learners and folds ----------------------------------------------------------------


@call("learner.custom", "user-supplied propensity and outcome learners under each method")
def _() -> Any:
    return {
        "iptw": analyze(cohort(), reading={"run_options": by("iptw", propensity_learner=NanLogit)}),
        "aipw": analyze(
            cohort(),
            reading={
                "run_options": by("aipw", propensity_learner=NanLogit, outcome_learner=NanRidge)
            },
        ),
        "dml": analyze(
            cohort(),
            reading={
                "run_options": by("dml", propensity_learner=NanLogit, outcome_learner=NanRidge)
            },
        ),
        "aipw_outcome_only": analyze(
            cohort(), reading={"run_options": by("aipw", outcome_learner=NanRidge)}
        ),
        "dml_propensity_only": analyze(
            cohort(), reading={"run_options": by("dml", propensity_learner=NanLogit)}
        ),
        "aipw_constant_outcome": analyze(
            cohort(), reading={"run_options": by("aipw", outcome_learner=Constant)}
        ),
        "aipw_constant_both": analyze(
            cohort(),
            reading={
                "run_options": by("aipw", propensity_learner=Constant, outcome_learner=Constant)
            },
        ),
        "iptw_three_arms": analyze(
            cohort(600, 2, arms=THREE),
            reading={"run_options": by("iptw", propensity_learner=NanLogit)},
        ),
        "iptw_categorical": analyze(
            cohort(),
            design=observational(("tenure", "tier")),
            reading={"run_options": by("iptw", propensity_learner=NanLogit)},
        ),
    }


@call(
    "learner.memorizer", "an IPTW learner that memorizes treatment: inside the gate, toward naive"
)
def _() -> Any:
    return {
        "iptw": analyze(
            cohort(), reading={"run_options": by("iptw", propensity_learner=Memorizer)}
        ),
        "aipw_cross_fitted": analyze(
            cohort(), reading={"run_options": by("aipw", propensity_learner=Memorizer)}
        ),
        "unadjusted": analyze(cohort(), reading={"run_options": by("unadjusted")}),
    }


@call(
    "learner.failures",
    "learners that raise, predict a wrong shape, NaN or an impossible propensity",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for label, learner in {
        "raises": RaisesAlways,
        "wrong_shape": WrongShape,
        "wrong_length": WrongLength,
        "nan": NanAlways,
        "out_of_range": OutOfRange,
        "saturated": Saturated,
    }.items():
        out[f"iptw.propensity.{label}"] = analyze(
            cohort(), reading={"run_options": by("iptw", propensity_learner=learner)}
        )
        out[f"aipw.propensity.{label}"] = analyze(
            cohort(), reading={"run_options": by("aipw", propensity_learner=learner)}
        )
        if label != "out_of_range" and label != "saturated":
            out[f"aipw.outcome.{label}"] = analyze(
                cohort(), reading={"run_options": by("aipw", outcome_learner=learner)}
            )
            out[f"dml.outcome.{label}"] = analyze(
                cohort(), reading={"run_options": by("dml", outcome_learner=learner)}
            )
    out["iptw.three_arms.saturated"] = analyze(
        cohort(600, 2, arms=THREE),
        reading={"run_options": by("iptw", propensity_learner=Saturated)},
    )
    out["aipw.three_arms.saturated.trim"] = analyze(
        cohort(600, 2, arms=THREE),
        design=observational(overlap="trim"),
        reading={"run_options": by("aipw", propensity_learner=Saturated)},
    )
    out["iptw.saturated.trim"] = analyze(
        cohort(),
        design=observational(overlap="trim"),
        reading={"run_options": by("iptw", propensity_learner=Saturated)},
    )
    return out


def schedule(name: str, frame: pl.DataFrame, **options: Any) -> dict[str, Any]:
    """The learner instances a method makes, in order, with the rows each fits and scores."""
    FIT_LOG.clear()
    learners: dict[str, Any] = {"propensity_learner": RecordedPropensity}
    if name != "iptw":
        learners["outcome_learner"] = RecordedOutcome
    design = options.pop("design", None)
    binding = options.pop("binding", {})
    run_options = {**by(name, **learners, **options.pop("method_options", {})), **options}
    out = analyze(frame, design=design, reading={"run_options": run_options}, **binding)
    return {"result": out, "schedule": list(FIT_LOG)}


@call("folds.schedule", "which learner instances each method makes and the rows every fit sees")
def _() -> Any:
    two, three = cohort(120, 4), cohort(240, 4, arms=THREE, strength=0.4)
    return {
        "iptw": schedule("iptw", two),
        "iptw.three_arms": schedule("iptw", three),
        "aipw": schedule("aipw", two),
        "aipw.three_arms": schedule("aipw", three),
        "dml": schedule("dml", two),
        "dml.three_arms": schedule("dml", three),
        "dml.absolute": schedule("dml", two, value_scale={"revenue": "absolute"}),
        "aipw.folds=2": schedule("aipw", two, method_options={"folds": 2}),
        "dml.folds=3": schedule("dml", two, method_options={"folds": 3}),
    }


@call("folds.order", "cross-fit folds follow unit identity: the same rows in another order")
def _() -> Any:
    frame = cohort(120, 4)
    return {
        "aipw": schedule("aipw", frame),
        "aipw.shuffled": schedule("aipw", shuffled(frame)),
        "dml.shuffled": schedule("dml", shuffled(frame)),
        "aipw.renamed_units": schedule(
            "aipw", frame.with_columns(("v" + pl.col("user_id")).alias("user_id"))
        ),
    }


@call("folds.values", "folds at its default, typical values, both ends and just outside them")
def _() -> Any:
    frame = cohort(60, 6)
    out: dict[str, Any] = {}
    for name in ("aipw", "dml"):
        for folds in (None, 2, 3, 5, 10, 30, 31, 1, 0, -2):
            out[f"{name}.folds={folds}"] = analyze(
                frame,
                reading={"run_options": by(name, **({} if folds is None else {"folds": folds}))},
            )
    return out


@call(
    "folds.small_arm", "an arm with fewer units than folds, and a fold whose training loses an arm"
)
def _() -> Any:
    frame = cohort(200, 7)
    treated = frame.filter(pl.col("variant") == "treatment")
    control = frame.filter(pl.col("variant") == "control")
    out: dict[str, Any] = {}
    for kept in (1, 2, 4, 5, 6):
        small = pl.concat([control, treated.head(kept)])
        for name in ("aipw", "dml", "iptw"):
            out[f"{name}.treated={kept}"] = analyze(small, reading={"run_options": by(name)})
    return out


# --------------------------------------------------------------------------------------
# gate.*: the identification gate
# --------------------------------------------------------------------------------------


@call(
    "gate.construction",
    "IdentificationGate, AdjustmentSet and Observational fields: accepted and refused values",
)
def _() -> Any:
    gates: dict[str, dict[str, Any]] = {
        "default": {},
        "min_propensity=0.05": {"min_propensity": 0.05},
        "min_propensity=1e-12": {"min_propensity": 1e-12},
        "min_propensity=0.4999999": {"min_propensity": 0.4999999},
        "min_propensity=0": {"min_propensity": 0.0},
        "min_propensity=0.5": {"min_propensity": 0.5},
        "min_propensity=-0.1": {"min_propensity": -0.1},
        "min_propensity=nan": {"min_propensity": math.nan},
        "min_propensity=inf": {"min_propensity": math.inf},
        "min_propensity=text": {"min_propensity": "0.05"},
        "min_propensity=words": {"min_propensity": "five"},
        "min_propensity=None": {"min_propensity": None},
        "max_smd=0": {"max_smd": 0.0},
        "max_smd=0.1": {"max_smd": 0.1},
        "max_smd=1e308": {"max_smd": 1e308},
        "max_smd=-1e-9": {"max_smd": -1e-9},
        "max_smd=inf": {"max_smd": math.inf},
        "max_smd=nan": {"max_smd": math.nan},
        "max_smd=text": {"max_smd": "tight"},
        "overlap=trim": {"overlap": "trim"},
        "overlap=drop": {"overlap": "drop"},
        "overlap=None": {"overlap": None},
        "unknown_field": {"clip": 0.01},
    }
    sets: dict[str, dict[str, Any]] = {
        "one": {"covariates": ("tenure",)},
        "list": {"covariates": ["tenure", "tier"]},
        "empty": {"covariates": ()},
        "duplicate": {"covariates": ("tenure", "tier", "tenure")},
        "bare_string": {"covariates": "tenure"},
        "not_text": {"covariates": (1, 2)},
        "missing_covariates": {},
        "missing=drop": {"covariates": ("tenure",), "missing": "drop"},
        "missing=None": {"covariates": ("tenure",), "missing": None},
        "unknown_field": {"covariates": ("tenure",), "interactions": True},
        **{
            f"missing={policy}": {"covariates": ("tenure",), "missing": policy}
            for policy in ("refuse", "impute-indicator", "pattern", "complete-case", "allow")
        },
    }
    adjustment = AdjustmentSet(covariates=("tenure",))
    designs: dict[str, dict[str, Any]] = {
        "minimal": {"control_group": "control", "adjustment": adjustment},
        "no_adjustment": {"control_group": "control"},
        "no_control": {"adjustment": adjustment},
        "control_not_text": {"control_group": 0, "adjustment": adjustment},
        "adjustment_mapping": {
            "control_group": "control",
            "adjustment": {"covariates": ["tenure"]},
        },
        "gate_mapping": {
            "control_group": "control",
            "adjustment": adjustment,
            "gate": {"overlap": "trim", "min_propensity": 0.1},
        },
        "allocation": {
            "control_group": "control",
            "adjustment": adjustment,
            "allocation": {"control": 0.5, "treatment": 0.5},
        },
        "allocation_scheme": {
            "control_group": "control",
            "adjustment": adjustment,
            "allocation_scheme": "complete",
        },
        "mechanism_randomized": {
            "mechanism": "randomized",
            "control_group": "control",
            "adjustment": adjustment,
        },
    }
    return {
        "gate": {k: attempt(lambda v=v: IdentificationGate(**v)) for k, v in gates.items()},
        "adjustment": {k: attempt(lambda v=v: AdjustmentSet(**v)) for k, v in sets.items()},
        "design": {k: attempt(lambda v=v: Observational(**v)) for k, v in designs.items()},
        "hashable": attempt(
            lambda: len({observational(), observational(), observational(overlap="trim")})
        ),
        "json_round_trip": attempt(
            lambda: Observational.model_validate_json(
                observational(("tenure", "tier"), missing="pattern", max_smd=0.2).model_dump_json()
            )
        ),
    }


def confounded(n: int = 400, seed: int = 1, **options: Any) -> pl.DataFrame:
    """A cohort whose arms barely overlap on tenure."""
    return cohort(n, seed, strength=6.0, **options)


@call(
    "gate.overlap_refused",
    "the default gate refuses fitted propensities outside the window, per method",
)
def _() -> Any:
    return {name: analyze(confounded(), reading={"run_options": by(name)}) for name in ADJUSTED}


@call(
    "gate.overlap_trim", "overlap='trim' drops units outside the window and names the retained set"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for name in ADJUSTED:
        for kind in ("mean", "conversion"):
            out[f"{name}.{kind}"] = analyze(
                confounded(),
                metrics=METRIC_KINDS[kind],
                design=observational(overlap="trim"),
                reading={"run_options": by(name)},
            )
    return out


@call(
    "gate.min_propensity",
    "min_propensity at its default, typical values and both ends, refuse and trim",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for g in (1e-12, 0.01, 0.05, 0.2, 0.4999999):
        for overlap in ("refuse", "trim"):
            out[f"g={g!r}.{overlap}"] = analyze(
                cohort(), design=observational(overlap=overlap, min_propensity=g)
            )
    return out


def treatment_propensities(frame: pl.DataFrame, control_group: str) -> tuple[float, float]:
    """The smallest and largest fitted treatment propensity, read from the gate's own refusal."""
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=MEAN,
        design=observational(control_group=control_group, min_propensity=0.4999999),
    )
    with reader:
        try:
            run(experiment, reader)
        except Exception as error:
            ((_, low, high),) = [
                entry for entry in error.context["propensity_ranges"] if entry[0] != control_group
            ]
            return low, high
    raise AssertionError("the gate did not refuse")


@call(
    "gate.min_propensity.threshold",
    "a window ending exactly at the extreme fitted propensity, and one float inside it, each side",
)
def _() -> Any:
    frame = cohort()
    out: dict[str, Any] = {}
    # With `treatment` as the treated arm the smallest propensity binds; with the arms
    # swapped the largest does.
    for control_group in ("control", "treatment"):
        low, high = treatment_propensities(frame, control_group)
        binding = "low" if low <= 1 - high else "high"
        # One float inside the window: above the smallest propensity, or with the window's
        # upper end one float below the largest.
        edge, inside = (
            (low, math.nextafter(low, 1.0))
            if binding == "low"
            else (1 - high, 1 - math.nextafter(high, 0.0))
        )
        side: dict[str, Any] = {"smallest": low, "largest": high, "binding": binding}
        for label, g in (("at", edge), ("inside", inside)):
            for overlap in ("refuse", "trim"):
                side[f"{label}.{overlap}"] = analyze(
                    frame,
                    design=observational(
                        control_group=control_group, overlap=overlap, min_propensity=g
                    ),
                )
        out[f"control={control_group}"] = side
    return out


@call("gate.trim_empties_arm", "a window so narrow that trimming leaves an arm empty")
def _() -> Any:
    return {
        "two_arms": analyze(
            confounded(), design=observational(overlap="trim", min_propensity=0.4999999)
        ),
        "three_arms": analyze(
            confounded(600, 2, arms=THREE), design=observational(overlap="trim", min_propensity=0.3)
        ),
        "aipw": analyze(
            confounded(),
            design=observational(overlap="trim", min_propensity=0.4999999),
            reading={"run_options": by("aipw")},
        ),
    }


@call(
    "gate.three_arms",
    "one shared mask over every marginal arm propensity, and an infeasible window",
)
def _() -> Any:
    frame = confounded(600, 2, arms=THREE)
    out: dict[str, Any] = {}
    for name in ADJUSTED:
        out[f"{name}.refuse"] = analyze(frame, reading={"run_options": by(name)})
        out[f"{name}.trim"] = analyze(
            frame,
            design=observational(overlap="trim", min_propensity=0.02),
            reading={"run_options": by(name)},
        )
    # Three arms times 0.4 exceeds one: no unit can clear the window.
    out["infeasible.refuse"] = analyze(
        cohort(600, 2, arms=THREE), design=observational(min_propensity=0.4)
    )
    out["infeasible.trim"] = analyze(
        cohort(600, 2, arms=THREE), design=observational(overlap="trim", min_propensity=0.4)
    )
    out["feasible_edge.trim"] = analyze(
        cohort(600, 2, arms=THREE), design=observational(overlap="trim", min_propensity=1 / 3)
    )
    return out


def imbalanced() -> pl.DataFrame:
    """Tier drives the arm but only tenure is adjusted for: tier stays unbalanced."""
    frame = cohort(600, 9)
    shift = pl.when(pl.col("variant") == "treatment").then(0.6).otherwise(0.0)
    return frame.with_columns((pl.col("plan_rank") + shift).alias("score"))


@call("gate.balance_advisory", "|SMD| above 0.1 warns under each method; below it does not")
def _() -> Any:
    out: dict[str, Any] = {}
    for name in ADJUSTED:
        out[f"{name}.balanced"] = analyze(cohort(), reading={"run_options": by(name)})
        out[f"{name}.imbalanced"] = analyze(
            confounded(), design=observational(overlap="trim"), reading={"run_options": by(name)}
        )
    out["iptw.constant_learner"] = analyze(
        cohort(), reading={"run_options": by("iptw", propensity_learner=Constant)}
    )
    out["three_arms.constant_learner"] = analyze(
        cohort(600, 2, arms=THREE), reading={"run_options": by("iptw", propensity_learner=Constant)}
    )
    return out


@call("gate.max_smd", "max_smd makes the balance check a refusal: values, both ends, each method")
def _() -> Any:
    out: dict[str, Any] = {}
    design = lambda limit: observational(("tenure", "tier"), max_smd=limit)  # noqa: E731
    for limit in (0.0, 0.01, 0.05, 0.1, 0.25, 1e308):
        out[f"iptw.max_smd={limit!r}"] = analyze(cohort(), design=design(limit))
        # A constant propensity leaves the raw imbalance in place.
        out[f"iptw.unweighted.max_smd={limit!r}"] = analyze(
            cohort(),
            design=design(limit),
            reading={"run_options": by("iptw", propensity_learner=Constant)},
        )
    for name in ("aipw", "dml"):
        for limit in (0.01, 0.1, 1e308):
            out[f"{name}.max_smd={limit!r}"] = analyze(
                cohort(), design=design(limit), reading={"run_options": by(name)}
            )
            out[f"{name}.unweighted.max_smd={limit!r}"] = analyze(
                cohort(),
                design=design(limit),
                reading={"run_options": by(name, propensity_learner=Constant)},
            )
    return out


@call("gate.max_smd.threshold", "max_smd exactly at the largest |SMD|, and one float under it")
def _() -> Any:
    frame = cohort()
    options = {"run_options": by("iptw", propensity_learner=Constant)}
    probe = analyze(frame, design=observational(max_smd=0.0), reading=options)
    smd = abs(float(probe["run"]["$raised"]["context"]["exceeded"][0][1].removeprefix("float:")))
    return {
        "smd": smd,
        "at": analyze(frame, design=observational(max_smd=smd), reading=options),
        "under": analyze(
            frame, design=observational(max_smd=math.nextafter(smd, 0.0)), reading=options
        ),
        "advisory_at_0.1": {
            "smd": smd,
            "default_gate": analyze(frame, reading=options),
        },
    }


@call(
    "gate.max_smd.three_arms",
    "the balance refusal names the comparison that failed, not the cohort",
)
def _() -> Any:
    frame = cohort(600, 2, arms=THREE)
    return {
        name: analyze(
            frame,
            design=observational(("tenure", "tier"), max_smd=0.02),
            reading={"run_options": by(name, propensity_learner=Constant)},
        )
        for name in ADJUSTED
    }


# --------------------------------------------------------------------------------------
# missing.*: missing covariate values under each AdjustmentSet(missing=...) policy
# --------------------------------------------------------------------------------------

POLICIES = ("refuse", "impute-indicator", "pattern", "complete-case", "allow")
NAN_LEARNERS = {
    "iptw": {"propensity_learner": NanLogit},
    "aipw": {"propensity_learner": NanLogit, "outcome_learner": NanRidge},
    "dml": {"propensity_learner": NanLogit, "outcome_learner": NanRidge},
}


def gappy(n: int = 400, seed: int = 1, **options: Any) -> pl.DataFrame:
    """A cohort with tenure missing on one unit in five and tier on another one in five:
    three missingness patterns, each well populated."""
    frame = cohort(n, seed, **options)
    return with_nulls(with_nulls(frame, "tenure", 5), "tier", 5, offset=1)


for _policy in POLICIES:
    call(
        f"missing.{_policy}",
        f"missing={_policy!r} with numeric and categorical gaps, each method and metric kind",
    )(
        lambda policy=_policy: {
            f"{name}.{kind}": analyze(
                gappy(),
                metrics=METRIC_KINDS[kind],
                design=observational(("tenure", "tier"), missing=policy),
                reading={
                    "run_options": by(name, **(NAN_LEARNERS[name] if policy == "allow" else {}))
                },
            )
            for name in ADJUSTED
            for kind in ("mean", "conversion")
        }
    )
    call(
        f"missing.{_policy}.complete_data",
        f"missing={_policy!r} when no covariate value is missing: the policy does nothing",
    )(
        lambda policy=_policy: {
            name: analyze(
                cohort(),
                design=observational(("tenure", "tier"), missing=policy),
                reading={
                    "run_options": by(name, **(NAN_LEARNERS[name] if policy == "allow" else {}))
                },
            )
            for name in ADJUSTED
        }
    )
    call(
        f"missing.{_policy}.three_arms",
        f"missing={_policy!r} with two treatments: one representation or retained set for all",
    )(
        lambda policy=_policy: {
            name: analyze(
                gappy(900, 2, arms=THREE),
                design=observational(("tenure", "tier"), missing=policy),
                reading={
                    "run_options": by(name, **(NAN_LEARNERS[name] if policy == "allow" else {}))
                },
            )
            for name in ADJUSTED
        }
    )


@call("missing.kinds", "what counts as missing: null, NaN, a null category, an empty string")
def _() -> Any:
    frame = cohort()
    nan_tenure = frame.with_columns(
        pl.when(pl.int_range(pl.len()) % 5 == 0)
        .then(float("nan"))
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    cases = {
        "null_numeric": (with_nulls(frame, "tenure", 5), ("tenure",)),
        "nan_numeric": (nan_tenure, ("tenure",)),
        "null_category": (with_nulls(frame, "tier", 5), ("tier",)),
        "empty_string_category": (with_nulls(frame, "tier", 5, value=""), ("tier",)),
        "null_integer": (with_nulls(frame, "plan_rank", 5), ("plan_rank",)),
        "null_boolean": (with_nulls(frame, "is_new", 5), ("is_new",)),
    }
    return {
        f"{label}.{policy}": analyze(data, design=observational(covariates, missing=policy))
        for label, (data, covariates) in cases.items()
        for policy in ("refuse", "impute-indicator", "complete-case")
    }


@call("missing.infinite", "an infinite covariate value under each policy: not a missing value")
def _() -> Any:
    frame = cohort()
    infinite = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(float("inf"))
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    negative = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(float("-inf"))
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    out = {
        f"inf.{policy}": analyze(
            infinite,
            design=observational(missing=policy),
            reading={
                "run_options": by("iptw", **(NAN_LEARNERS["iptw"] if policy == "allow" else {}))
            },
        )
        for policy in POLICIES
    }
    out["-inf.allow"] = analyze(
        negative,
        design=observational(missing="allow"),
        reading={"run_options": by("aipw", **NAN_LEARNERS["aipw"])},
    )
    out["inf_and_null.allow"] = analyze(
        with_nulls(infinite, "tenure", 5, offset=1),
        design=observational(missing="allow"),
        reading={"run_options": by("iptw", **NAN_LEARNERS["iptw"])},
    )
    return out


@call("missing.whole_column", "a covariate missing on every unit, or on every unit of one arm")
def _() -> Any:
    frame = cohort()
    empty = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("tenure"))
    one_arm = frame.with_columns(
        pl.when(pl.col("variant") == "treatment")
        .then(None)
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    out: dict[str, Any] = {}
    for policy in POLICIES:
        options = {"run_options": by("iptw", **(NAN_LEARNERS["iptw"] if policy == "allow" else {}))}
        out[f"empty.{policy}"] = analyze(
            empty, design=observational(("tenure", "plan_rank"), missing=policy), reading=options
        )
        out[f"one_arm.{policy}"] = analyze(
            one_arm, design=observational(("tenure", "plan_rank"), missing=policy), reading=options
        )
    return out


@call(
    "missing.complete_case.empties_arm", "complete-case leaving an arm with no fully observed unit"
)
def _() -> Any:
    frame = cohort()
    one_arm = frame.with_columns(
        pl.when(pl.col("variant") == "treatment")
        .then(None)
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    return {
        name: analyze(
            one_arm,
            design=observational(("tenure", "plan_rank"), missing="complete-case"),
            reading={"run_options": by(name)},
        )
        for name in ADJUSTED
    }


@call(
    "missing.complete_case.then_trim",
    "complete-case and trimming together: both restrictions in the label",
)
def _() -> Any:
    return {
        name: analyze(
            with_nulls(confounded(), "tenure", 9),
            design=observational(missing="complete-case", overlap="trim"),
            reading={"run_options": by(name)},
        )
        for name in ADJUSTED
    }


def patterned(n: int, per_pattern: Sequence[int]) -> pl.DataFrame:
    """A cohort whose first units are missing tenure, the next plan_rank, the next both."""
    frame = cohort(n, 8)
    index = pl.int_range(pl.len())
    first, second, both = per_pattern
    return frame.with_columns(
        pl.when((index < first) | ((index >= first + second) & (index < first + second + both)))
        .then(None)
        .otherwise(pl.col("tenure"))
        .alias("tenure"),
        pl.when((index >= first) & (index < first + second + both))
        .then(None)
        .otherwise(pl.col("plan_rank"))
        .alias("plan_rank"),
    )


@call("missing.pattern.floor", "pattern needs 30 units in each missingness pattern: 29, 30 and 31")
def _() -> Any:
    out: dict[str, Any] = {}
    for size in (29, 30, 31):
        out[f"smallest={size}"] = analyze(
            patterned(600, (80, 80, size)),
            design=observational(("tenure", "plan_rank"), missing="pattern"),
        )
    out["three_arms.smallest_comparison"] = analyze(
        with_nulls(cohort(260, 8, arms=THREE), "tenure", 4),
        design=observational(("tenure", "plan_rank"), missing="pattern"),
    )
    return out


@call("missing.pattern.cap", "pattern refuses more than 20 missingness patterns: 20 and 21")
def _() -> Any:
    def many(patterns: int) -> tuple[pl.DataFrame, tuple[str, ...]]:
        # Five covariates give up to 32 patterns; units cycle through the first `patterns`.
        frame = cohort(150 * patterns, 12, strength=0.3)
        names = ("tenure", "plan_rank", "is_new", "sessions", "orders")
        index = pl.int_range(pl.len()) % patterns
        return (
            frame.with_columns(
                [
                    pl.when((index // (2**bit)) % 2 == 1)
                    .then(None)
                    .otherwise(pl.col(name))
                    .alias(name)
                    for bit, name in enumerate(names)
                ]
            ),
            names,
        )

    out: dict[str, Any] = {}
    for patterns in (20, 21):
        data, names = many(patterns)
        out[f"patterns={patterns}"] = analyze(data, design=observational(names, missing="pattern"))
    return out


@call(
    "missing.pattern.custom_learner",
    "pattern with a user-supplied propensity learner, and under a cluster",
)
def _() -> Any:
    data = with_nulls(cohort(), "tenure", 4)
    design = observational(("tenure", "plan_rank"), missing="pattern")
    return {
        "custom_learner": analyze(
            data, design=design, reading={"run_options": by("iptw", propensity_learner=NanLogit)}
        ),
        "clustered": analyze(data, design=design, cluster="geo"),
        "trim": analyze(
            with_nulls(confounded(), "tenure", 4),
            design=observational(("tenure", "plan_rank"), missing="pattern", overlap="trim"),
        ),
        "max_smd": analyze(
            data, design=observational(("tenure", "plan_rank"), missing="pattern", max_smd=0.01)
        ),
        "categorical": analyze(
            with_nulls(cohort(), "tier", 4),
            design=observational(("tenure", "tier"), missing="pattern"),
        ),
    }


@call(
    "missing.allow.learners",
    "allow needs every learner explicit; defaulted learners refuse before data",
)
def _() -> Any:
    design = observational(("tenure", "tier"), missing="allow")
    out: dict[str, Any] = {}
    for label, options in {
        "iptw.default": by("iptw"),
        "aipw.default": by("aipw"),
        "aipw.propensity_only": by("aipw", propensity_learner=NanLogit),
        "aipw.outcome_only": by("aipw", outcome_learner=NanRidge),
        "dml.default": by("dml"),
        "dml.outcome_only": by("dml", outcome_learner=NanRidge),
        "unadjusted": by("unadjusted"),
    }.items():
        out[f"gaps.{label}"] = analyze(gappy(), design=design, reading={"run_options": options})
        out[f"complete.{label}"] = analyze(
            cohort(), design=design, reading={"run_options": options}
        )
    return out


@call(
    "missing.allow.probe",
    "allow probes each learner with NaN: one that raises, one that answers NaN",
)
def _() -> Any:
    design = observational(("tenure", "tier"), missing="allow")
    out: dict[str, Any] = {}
    for label, learner in {
        "raises_on_nan": RaisesOnNan,
        "raises_always": RaisesAlways,
        "nan_where_nan": NanOut,
        "nan_always": NanAlways,
        "wrong_shape": WrongShape,
        "out_of_range": OutOfRange,
    }.items():
        out[f"iptw.{label}"] = analyze(
            gappy(), design=design, reading={"run_options": by("iptw", propensity_learner=learner)}
        )
        out[f"aipw.propensity.{label}"] = analyze(
            gappy(),
            design=design,
            reading={
                "run_options": by("aipw", propensity_learner=learner, outcome_learner=NanRidge)
            },
        )
        out[f"aipw.outcome.{label}"] = analyze(
            gappy(),
            design=design,
            reading={
                "run_options": by("aipw", propensity_learner=NanLogit, outcome_learner=learner)
            },
        )
        out[f"dml.outcome.{label}"] = analyze(
            gappy(),
            design=design,
            reading={
                "run_options": by("dml", propensity_learner=NanLogit, outcome_learner=learner)
            },
        )
    # Without NaN in the data no probe runs: a learner that would fail it is never asked.
    out["complete.raises_on_nan"] = analyze(
        cohort(), design=design, reading={"run_options": by("iptw", propensity_learner=RaisesOnNan)}
    )
    return out


@call("missing.allow.schedule", "allow's probe instances and the NaN each fit receives, per method")
def _() -> Any:
    design = observational(("tenure", "tier"), missing="allow")
    return {name: schedule(name, gappy(200, 4), design=design) for name in ADJUSTED} | {
        "aipw.complete": schedule("aipw", cohort(200, 4), design=design),
        "iptw.one_level_category": schedule(
            "iptw",
            with_nulls(cohort(200, 4).with_columns(pl.lit("basic").alias("tier")), "tier", 5),
            design=design,
        ),
    }


@call(
    "missing.allow.balance",
    "allow checks balance on imputed values, indicators and their interactions",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for name in ADJUSTED:
        out[f"{name}.advisory"] = analyze(
            gappy(),
            design=observational(("tenure", "tier"), missing="allow"),
            reading={
                "run_options": by(name, **{**NAN_LEARNERS[name], "propensity_learner": Constant})
            },
        )
        out[f"{name}.max_smd=0"] = analyze(
            gappy(),
            design=observational(("tenure", "tier"), missing="allow", max_smd=0.0),
            reading={"run_options": by(name, **NAN_LEARNERS[name])},
        )
    out["iptw.three_arms.max_smd=0"] = analyze(
        gappy(900, 2, arms=THREE),
        design=observational(("tenure", "plan_rank"), missing="allow", max_smd=0.0),
        reading={"run_options": by("iptw", **NAN_LEARNERS["iptw"])},
    )
    return out


@call(
    "missing.impute_indicator.balance", "impute-indicator adds each indicator to the balance check"
)
def _() -> Any:
    return {
        name: analyze(
            gappy(),
            design=observational(("tenure", "tier"), missing="impute-indicator", max_smd=0.0),
            reading={"run_options": by(name)},
        )
        for name in ADJUSTED
    }


# --------------------------------------------------------------------------------------
# covariate.*: covariate columns and their encoding
# --------------------------------------------------------------------------------------


@call("covariate.dtypes", "numeric, boolean and string covariates alone and together, each method")
def _() -> Any:
    sets = {
        "float": ("tenure",),
        "integer": ("plan_rank",),
        "boolean": ("is_new",),
        "string": ("tier",),
        "all": ("tenure", "plan_rank", "is_new", "tier"),
        "integer_coded_category_and_string": ("plan_rank", "tier"),
    }
    return {
        f"{label}.{name}": analyze(
            cohort(), design=observational(covariates), reading={"run_options": by(name)}
        )
        for label, covariates in sets.items()
        for name in ADJUSTED
    }


@call(
    "covariate.column_types",
    "covariate column types by library: categorical, enum, object, decimal, date, list",
)
def _() -> Any:
    frame = cohort()
    base = frame.to_pandas()
    polars_cases = {
        "polars.categorical": frame.with_columns(pl.col("tier").cast(pl.Categorical)),
        "polars.enum": frame.with_columns(pl.col("tier").cast(pl.Enum(list(TIERS)))),
        "polars.int8": frame.with_columns(pl.col("plan_rank").cast(pl.Int8).alias("tier")),
        "polars.uint64": frame.with_columns(pl.col("plan_rank").cast(pl.UInt64).alias("tier")),
        "polars.float32": frame.with_columns(pl.col("tenure").cast(pl.Float32).alias("tier")),
        "polars.decimal": frame.with_columns(
            pl.col("plan_rank").cast(pl.Decimal(10, 2)).alias("tier")
        ),
        "polars.date": frame.with_columns(
            (pl.date(2025, 1, 1) + pl.duration(days=pl.col("plan_rank"))).alias("tier")
        ),
        "polars.datetime": frame.with_columns(
            (pl.datetime(2025, 1, 1) + pl.duration(days=pl.col("plan_rank"))).alias("tier")
        ),
        "polars.duration": frame.with_columns(pl.duration(days=pl.col("plan_rank")).alias("tier")),
        "polars.list": frame.with_columns(pl.concat_list("plan_rank", "sessions").alias("tier")),
        "polars.struct": frame.with_columns(pl.struct("plan_rank", "sessions").alias("tier")),
        "polars.binary": frame.with_columns(pl.col("tier").cast(pl.Binary)),
        "polars.null": frame.with_columns(pl.lit(None).alias("tier")),
    }
    pandas_cases = {
        "pandas.object_strings": base.assign(tier=base["tier"].astype(object)),
        "pandas.category": base.assign(tier=base["tier"].astype("category")),
        "pandas.string": base.assign(tier=base["tier"].astype("string")),
        "pandas.object_numbers": base.assign(tier=base["plan_rank"].astype(object)),
        "pandas.object_mixed": base.assign(
            tier=[
                t if i % 2 else r
                for i, (t, r) in enumerate(zip(base["tier"], base["plan_rank"], strict=True))
            ]
        ),
        "pandas.object_decimal": base.assign(tier=[Decimal(int(r)) for r in base["plan_rank"]]),
        "pandas.object_with_none": base.assign(
            tier=[None if i % 9 == 0 else t for i, t in enumerate(base["tier"])]
        ),
        "pandas.nullable_int": base.assign(tier=base["plan_rank"].astype("Int64")),
        "pandas.datetime": base.assign(
            tier=pd.Timestamp("2025-01-01") + pd.to_timedelta(base["plan_rank"], "D")
        ),
    }
    arrow = frame.to_arrow()
    arrow_cases = {
        "pyarrow.dictionary": arrow.set_column(
            arrow.schema.get_field_index("tier"), "tier", arrow["tier"].dictionary_encode()
        ),
        "pyarrow.large_string": arrow.set_column(
            arrow.schema.get_field_index("tier"), "tier", arrow["tier"].cast(pa.large_string())
        ),
    }
    return {
        label: analyze(data, design=observational(("tenure", "tier")))
        for label, data in {**polars_cases, **pandas_cases, **arrow_cases}.items()
    }


@call(
    "covariate.names", "covariates the frame lacks, or that share a name with another bound column"
)
def _() -> Any:
    frame = cohort()
    out = {
        "absent": analyze(frame, design=observational(("tenure", "age"))),
        "is_the_metric": analyze(frame, design=observational(("revenue",))),
        "is_another_metric": analyze(
            frame,
            metrics=[*MEAN, *CONVERSION],
            design=observational(("tenure", "converted")),
        ),
        "is_the_unit": analyze(frame, design=observational(("user_id",))),
        "is_the_group": analyze(frame, design=observational(("variant",))),
        "is_the_cluster": analyze(frame, design=observational(("tenure", "geo")), cluster="geo"),
        "named_y": analyze(frame.rename({"tenure": "y"}), design=observational(("y",))),
        "named_group_id": analyze(
            frame.rename({"tenure": "group_id"}), design=observational(("group_id",))
        ),
        "named_unit_id": analyze(
            frame.rename({"tenure": "unit_id"}), design=observational(("unit_id",))
        ),
        "named_x": analyze(frame.rename({"tenure": "x"}), design=observational(("x",))),
        "named_n": analyze(frame.rename({"tenure": "n"}), design=observational(("n",))),
        "named_cluster_id": analyze(
            frame.rename({"tenure": "cluster_id"}),
            design=observational(("cluster_id",)),
            cluster="geo",
        ),
        "with_spaces": analyze(
            frame.rename({"tenure": "tenure (days)"}), design=observational(("tenure (days)",))
        ),
        "order_swapped": {
            "tenure_first": analyze(frame, design=observational(("tenure", "plan_rank", "tier"))),
            "tier_first": analyze(frame, design=observational(("tier", "plan_rank", "tenure"))),
        },
    }
    return out


@call(
    "covariate.degenerate",
    "a constant covariate, a one-level category, collinear and duplicated columns",
)
def _() -> Any:
    frame = cohort()
    cases = {
        "constant_numeric": (frame.with_columns(pl.lit(3.0).alias("flat")), ("tenure", "flat")),
        "constant_only": (frame.with_columns(pl.lit(3.0).alias("flat")), ("flat",)),
        "one_level_category": (frame.with_columns(pl.lit("all").alias("flat")), ("tenure", "flat")),
        "one_level_only": (frame.with_columns(pl.lit("all").alias("flat")), ("flat",)),
        "copy_of_another": (frame.with_columns(pl.col("tenure").alias("flat")), ("tenure", "flat")),
        "collinear": (
            frame.with_columns((2 * pl.col("tenure") + 1).alias("flat")),
            ("tenure", "flat"),
        ),
        "category_copy_of_rank": (frame, ("plan_rank", "tier")),
        "huge_scale": (frame.with_columns((pl.col("tenure") * 1e12).alias("flat")), ("flat",)),
        "tiny_scale": (frame.with_columns((pl.col("tenure") * 1e-12).alias("flat")), ("flat",)),
        "large_offset": (frame.with_columns((pl.col("tenure") + 1e9).alias("flat")), ("flat",)),
        "arm_indicator": (
            frame.with_columns((pl.col("variant") == "treatment").alias("flat")),
            ("flat",),
        ),
    }
    return {
        f"{label}.{name}": analyze(
            data, design=observational(covariates), reading={"run_options": by(name)}
        )
        for label, (data, covariates) in cases.items()
        for name in ADJUSTED
    }


def rare_levels(n: int = 300, seed: int = 13, **options: Any) -> pl.DataFrame:
    """A cohort whose ``tier`` has three more levels, each held by a single unit."""
    frame = cohort(n, seed, **options)
    index = pl.int_range(pl.len())
    return frame.with_columns(
        pl.when(index == 5)
        .then(pl.lit("solo"))
        .when(index == 41)
        .then(pl.lit("single"))
        .when(index == 77)
        .then(pl.lit("lone"))
        .otherwise(pl.col("tier"))
        .alias("tier")
    )


@call(
    "covariate.unseen_level", "a level absent from a fit's training rows: the advisory and the note"
)
def _() -> Any:
    frame = rare_levels()
    design = observational(("tenure", "tier"))
    out = {
        name: analyze(frame, design=design, reading={"run_options": by(name)}) for name in ADJUSTED
    }
    out["aipw.folds=2"] = analyze(
        frame, design=design, reading={"run_options": by("aipw", folds=2)}
    )
    out["dml.absolute"] = analyze(
        frame,
        design=design,
        reading={"run_options": {**by("dml"), "value_scale": {"revenue": "absolute"}}},
    )
    out["aipw.three_arms"] = analyze(
        rare_levels(450, arms=THREE), design=design, reading={"run_options": by("aipw")}
    )
    out["aipw.impute_indicator"] = analyze(
        with_nulls(frame, "tenure", 6),
        design=observational(("tenure", "tier"), missing="impute-indicator"),
        reading={"run_options": by("aipw")},
    )
    out["aipw.clustered"] = analyze(
        frame, design=design, cluster="geo", reading={"run_options": by("aipw")}
    )
    # In-sample IPTW meets an unseen level only through another arm's units: a level held by
    # one treatment is absent from the other treatment's fit against control.
    held_by_b = cohort(600, 2, arms=THREE).with_columns(
        pl.when((pl.col("variant") == "treat_b") & (pl.int_range(pl.len()) % 6 == 0))
        .then(pl.lit("legacy"))
        .otherwise(pl.col("tier"))
        .alias("tier")
    )
    out["iptw.three_arms.refuse"] = analyze(held_by_b, design=design)
    out["iptw.three_arms.trim"] = analyze(
        held_by_b, design=observational(("tenure", "tier"), overlap="trim")
    )
    out["iptw.level_in_one_arm_only"] = analyze(
        cohort().with_columns(
            pl.when((pl.col("variant") == "control") & (pl.int_range(pl.len()) % 10 == 0))
            .then(pl.lit("legacy"))
            .otherwise(pl.col("tier"))
            .alias("tier")
        ),
        design=design,
    )
    return out


@call(
    "covariate.reference_level",
    "the modal level is each fit's reference: ties and relabelled levels",
)
def _() -> Any:
    frame = cohort()
    relabel = {"basic": "zeta", "plus": "alpha", "pro": "mid"}
    tied = frame.with_columns(pl.Series("tier", [TIERS[i % 3] for i in range(frame.height)]))
    return {
        "as_is": analyze(frame, design=observational(("tier",), max_smd=0.0)),
        "relabelled": analyze(
            frame.with_columns(pl.col("tier").replace(relabel)),
            design=observational(("tier",), max_smd=0.0),
        ),
        "tied_counts": analyze(tied, design=observational(("tier",), max_smd=0.0)),
        "tied_counts.shuffled": analyze(
            shuffled(tied), design=observational(("tier",), max_smd=0.0)
        ),
        "many_levels": analyze(
            frame.with_columns((pl.int_range(pl.len()) % 25).cast(pl.String).alias("tier")),
            design=observational(("tenure", "tier")),
        ),
    }


# --------------------------------------------------------------------------------------
# scale.*: value_scale, the per-metric reporting scale
# --------------------------------------------------------------------------------------

BOTH = [*MEAN, *CONVERSION]


@call(
    "scale.values",
    "value_scale values per metric: relative, absolute, mixed, unknown names and values",
)
def _() -> Any:
    requests: dict[str, Any] = {
        "none": None,
        "empty": {},
        "relative": {"revenue": "relative"},
        "absolute": {"revenue": "absolute"},
        "both_absolute": {"revenue": "absolute", "converted": "absolute"},
        "mixed": {"revenue": "absolute", "converted": "relative"},
        "unknown_metric": {"profit": "absolute"},
        "unknown_and_known": {"revenue": "absolute", "profit": "relative"},
        "unknown_value": {"revenue": "log"},
        "uppercase": {"revenue": "Absolute"},
        "none_value": {"revenue": None},
        "not_a_mapping": "absolute",
        "list": [("revenue", "absolute")],
    }
    return {
        label: analyze(
            cohort(),
            metrics=BOTH,
            reading={"run_options": {} if label == "none" else {"value_scale": request}},
        )
        for label, request in requests.items()
    }


@call(
    "scale.absolute.methods",
    "an absolute request beside unadjusted, and on a ratio or quantile metric",
)
def _() -> Any:
    absolute = {"value_scale": {"revenue": "absolute"}}
    out = {
        "unadjusted_decides": analyze(
            cohort(), reading={"run_options": {**by("unadjusted"), **absolute}}
        ),
        "unadjusted_sensitivity": analyze(
            cohort(), reading={"run_options": {**by("iptw", "unadjusted"), **absolute}}
        ),
        "all_adjusted": analyze(
            cohort(), reading={"run_options": {**by("aipw", "iptw", "dml"), **absolute}}
        ),
        "unadjusted_on_another_metric": analyze(
            cohort(),
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(
                    name="converted", type="conversion", decision_method=Method(name="unadjusted")
                ),
            ],
            reading={"run_options": absolute},
        ),
        "ratio": analyze(
            cohort(),
            metrics=[*MEAN, *RATIO],
            reading={"run_options": {"value_scale": {"order_rate": "absolute"}}},
        ),
        "ratio_relative": analyze(
            cohort(),
            metrics=[*MEAN, *RATIO],
            reading={"run_options": {"value_scale": {"order_rate": "relative"}}},
        ),
        "quantile": analyze(
            cohort(),
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            reading={"run_options": absolute},
        ),
    }
    return out


@call(
    "scale.absolute.zero_baseline",
    "a control mean of exactly zero: no relative point, an additive one",
)
def _() -> Any:
    frame = cohort()
    centred = frame.with_columns(
        pl.when(pl.col("variant") == "control")
        .then(0.0)
        .otherwise(pl.col("revenue") - 20)
        .alias("revenue")
    )
    balanced = frame.with_columns(
        pl.when(pl.col("variant") == "control")
        .then(pl.when(pl.int_range(pl.len()) % 2 == 0).then(1.0).otherwise(-1.0))
        .otherwise(pl.col("revenue") - 20)
        .alias("revenue")
    )
    out: dict[str, Any] = {}
    for label, data in (("all_zero_control", centred), ("symmetric_control", balanced)):
        for name in (*ADJUSTED, "unadjusted"):
            out[f"{label}.{name}.relative"] = analyze(data, reading={"run_options": by(name)})
            if name != "unadjusted":
                out[f"{label}.{name}.absolute"] = analyze(
                    data,
                    reading={"run_options": {**by(name), "value_scale": {"revenue": "absolute"}}},
                )
    return out


@call(
    "scale.relative.weak_baseline",
    "control means near zero and below it: the shape of the relative set",
)
def _() -> Any:
    frame = cohort()
    out: dict[str, Any] = {}
    for shift in (20.0, 21.0, 21.3, 21.6, 22.5, 40.0):
        data = frame.with_columns((pl.col("revenue") - shift).alias("revenue"))
        for name in ADJUSTED:
            out[f"shift={shift!r}.{name}"] = analyze(data, reading={"run_options": by(name)})
    return out


# --------------------------------------------------------------------------------------
# edge.*: outcomes, units and arms at their edges
# --------------------------------------------------------------------------------------


def all_methods(frame: Any, **options: Any) -> dict[str, Any]:
    """The same rows under each adjusted method and the unadjusted comparison, one run each."""
    reading = dict(options.pop("reading", {}))
    extra = reading.pop("run_options", {})
    return {
        name: analyze(frame, reading={**reading, "run_options": {**by(name), **extra}}, **options)
        for name in (*ADJUSTED, "unadjusted")
    }


@call("edge.row_order", "the same rows in another order under every method")
def _() -> Any:
    frame = cohort(300, 3)
    return {"as_given": all_methods(frame), "shuffled": all_methods(shuffled(frame))}


@call("edge.outcome_offset", "a constant added to every outcome: the additive effect and its error")
def _() -> Any:
    frame = cohort(300, 3)
    out: dict[str, Any] = {}
    for offset in (0.0, 1e6, 1e9, 1e12, -1e9, 2.0**53):
        out[f"offset={offset!r}"] = all_methods(
            frame.with_columns((pl.col("revenue") + offset).alias("revenue"))
        )
    out["offset=1e9.custom_learners"] = analyze(
        frame.with_columns((pl.col("revenue") + 1e9).alias("revenue")),
        reading={"run_options": by("aipw", propensity_learner=NanLogit, outcome_learner=NanRidge)},
    )
    return out


@call("edge.outcome_scale", "outcomes scaled toward overflow and underflow")
def _() -> Any:
    frame = cohort(300, 3)
    out: dict[str, Any] = {}
    for scale in (1e-300, 1e-160, 1e100, 1e150, 1e160, 1e300, 8e306):
        out[f"scale={scale!r}"] = all_methods(
            frame.with_columns((pl.col("revenue") * scale).alias("revenue"))
        )
    return out


@call("edge.integers_above_2_53", "integer outcomes at neighbouring values above 2**53")
def _() -> Any:
    frame = cohort(300, 3)
    base = 2**53
    index = pl.int_range(pl.len())
    stepped = frame.with_columns(
        (
            pl.lit(base, dtype=pl.Int64)
            + (index % 3)
            + pl.when(pl.col("variant") == "treatment").then(2).otherwise(0)
        )
        .cast(pl.Int64)
        .alias("revenue")
    )
    return {
        "int64": all_methods(stepped),
        "float64": all_methods(stepped.with_columns(pl.col("revenue").cast(pl.Float64))),
        "uint64": all_methods(stepped.with_columns(pl.col("revenue").cast(pl.UInt64))),
        "covariate_above_2_53": all_methods(
            frame.with_columns((pl.lit(base, dtype=pl.Int64) + pl.col("plan_rank")).alias("big")),
            design=observational(("big",)),
        ),
    }


@call("edge.decimals", "decimal outcomes and covariates")
def _() -> Any:
    frame = cohort(300, 3)
    exact = frame.with_columns(pl.col("revenue").round(2))
    return {
        "float_rounded": all_methods(exact),
        "decimal_outcome": all_methods(
            exact.with_columns(pl.col("revenue").cast(pl.Decimal(18, 2)))
        ),
        "decimal_covariate": all_methods(
            exact.with_columns(pl.col("tenure").round(3).cast(pl.Decimal(18, 3)))
        ),
        "pandas_decimal_outcome": analyze(
            exact.to_pandas().assign(revenue=[Decimal(str(v)) for v in exact["revenue"].to_list()])
        ),
    }


@call("edge.no_variance", "outcomes without variance: everywhere, within each arm, within one arm")
def _() -> Any:
    frame = cohort(300, 3)
    treated = pl.col("variant") == "treatment"
    cases = {
        "same_everywhere": frame.with_columns(pl.lit(5.0).alias("revenue")),
        "zero_everywhere": frame.with_columns(pl.lit(0.0).alias("revenue")),
        "constant_per_arm": frame.with_columns(
            pl.when(treated).then(6.0).otherwise(5.0).alias("revenue")
        ),
        "constant_control": frame.with_columns(
            pl.when(treated).then(pl.col("revenue")).otherwise(5.0).alias("revenue")
        ),
        "constant_treatment": frame.with_columns(
            pl.when(treated).then(6.0).otherwise(pl.col("revenue")).alias("revenue")
        ),
        "linear_in_covariate": frame.with_columns((3.0 + 2.0 * pl.col("tenure")).alias("revenue")),
    }
    out = {label: all_methods(data) for label, data in cases.items()}
    out["constant_per_arm.absolute"] = {
        name: analyze(
            cases["constant_per_arm"],
            reading={"run_options": {**by(name), "value_scale": {"revenue": "absolute"}}},
        )
        for name in ADJUSTED
    }
    out["conversion.none_convert"] = all_methods(
        frame.with_columns(pl.lit(0).alias("converted")), metrics=CONVERSION
    )
    out["conversion.all_convert"] = all_methods(
        frame.with_columns(pl.lit(1).alias("converted")), metrics=CONVERSION
    )
    out["conversion.control_never"] = all_methods(
        frame.with_columns(
            pl.when(treated).then(pl.col("converted")).otherwise(0).alias("converted")
        ),
        metrics=CONVERSION,
    )
    return out


@call(
    "edge.outcome_values",
    "outcome values a metric kind may not expect: nulls, NaN, infinities, non-binary",
)
def _() -> Any:
    frame = cohort(300, 3)
    index = pl.int_range(pl.len())
    hit = index % 20 == 0
    out: dict[str, Any] = {}
    for missing in ("error", "zero", "skip", "impute", "drop"):
        try:
            spec = [MetricSpec(name="revenue", type="mean", missing=missing)]
        except Exception as error:
            out[f"null.missing={missing}"] = {"metric": {"$raised": raised(error)}}
            continue
        out[f"null.missing={missing}"] = all_methods(with_nulls(frame, "revenue", 20), metrics=spec)
    out["nan"] = all_methods(
        frame.with_columns(
            pl.when(hit).then(float("nan")).otherwise(pl.col("revenue")).alias("revenue")
        )
    )
    out["inf"] = all_methods(
        frame.with_columns(
            pl.when(index == 3).then(float("inf")).otherwise(pl.col("revenue")).alias("revenue")
        )
    )
    out["text"] = all_methods(frame.with_columns(pl.col("revenue").cast(pl.String)))
    out["boolean_mean"] = all_methods(frame.with_columns((pl.col("revenue") > 21).alias("revenue")))
    out["conversion.boolean"] = all_methods(
        frame.with_columns(pl.col("converted").cast(pl.Boolean)), metrics=CONVERSION
    )
    out["conversion.counts"] = all_methods(
        frame.with_columns(pl.col("orders").alias("converted")), metrics=CONVERSION
    )
    out["conversion.fractions"] = all_methods(
        frame.with_columns((pl.col("converted") * 0.5).alias("converted")), metrics=CONVERSION
    )
    out["conversion.null"] = all_methods(with_nulls(frame, "converted", 20), metrics=CONVERSION)
    return out


@call("edge.units", "unit identifiers: integers, duplicates, nulls and labels that collide as text")
def _() -> Any:
    frame = cohort(300, 3)
    index = pl.int_range(pl.len())
    return {
        "integer_ids": all_methods(frame.with_columns(index.alias("user_id"))),
        "float_ids": all_methods(frame.with_columns((index * 1.0).alias("user_id"))),
        "duplicate_id": all_methods(
            frame.with_columns(
                pl.when(index == 1)
                .then(pl.lit("u0000"))
                .otherwise(pl.col("user_id"))
                .alias("user_id")
            )
        ),
        "null_id": all_methods(with_nulls(frame, "user_id", 150)),
        "ids_differ_by_case": all_methods(
            frame.with_columns(
                pl.when(index == 1)
                .then(pl.lit("U0000"))
                .otherwise(pl.col("user_id"))
                .alias("user_id")
            )
        ),
        "ids_with_spaces": all_methods(
            frame.with_columns((pl.col("user_id") + " ").alias("user_id"))
        ),
    }


@call("edge.arms", "arms at their edges: one arm, no control, tiny arms, null and non-text labels")
def _() -> Any:
    frame = cohort(300, 3)
    index = pl.int_range(pl.len())
    control = frame.filter(pl.col("variant") == "control")
    treated = frame.filter(pl.col("variant") == "treatment")
    cases: dict[str, tuple[Any, dict[str, Any]]] = {
        "control_only": (control, {}),
        "treatment_only": (treated, {}),
        "control_misnamed": (frame, {"design": observational(control_group="baseline")}),
        "one_control_unit": (pl.concat([control.head(1), treated]), {}),
        "two_control_units": (pl.concat([control.head(2), treated]), {}),
        "one_treated_unit": (pl.concat([control, treated.head(1)]), {}),
        "two_treated_units": (pl.concat([control, treated.head(2)]), {}),
        "one_unit_each": (pl.concat([control.head(1), treated.head(1)]), {}),
        "empty_frame": (frame.head(0), {}),
        "null_group": (with_nulls(frame, "variant", 50), {}),
        "null_group.exclude": (with_nulls(frame, "variant", 50), {"on_unassigned": "exclude"}),
        "integer_groups": (
            frame.with_columns((pl.col("variant") == "treatment").cast(pl.Int64).alias("variant")),
            {"design": observational(control_group="0")},
        ),
        "boolean_groups": (
            frame.with_columns((pl.col("variant") == "treatment").alias("variant")),
            {"design": observational(control_group="False")},
        ),
        "control_argument_agrees": (frame, {"control": "control"}),
        "control_argument_differs": (frame, {"control": "treatment"}),
        "five_arms": (cohort(900, 3, arms=("control", "a", "b", "c", "d"), strength=0.3), {}),
        "treatment_sorts_first": (
            frame.with_columns(pl.col("variant").replace({"treatment": "alpha"})),
            {},
        ),
        "tiny_third_arm": (
            frame.with_columns(
                pl.when(index < 3)
                .then(pl.lit("pilot"))
                .otherwise(pl.col("variant"))
                .alias("variant")
            ),
            {},
        ),
    }
    return {label: all_methods(data, **options) for label, (data, options) in cases.items()}


@call("edge.metric_gaps", "a metric with no observations in one arm, beside a metric that has them")
def _() -> Any:
    frame = cohort(300, 3)
    treated = pl.col("variant") == "treatment"
    data = frame.with_columns(
        pl.when(treated).then(None).otherwise(pl.col("revenue")).alias("treated_blank"),
        pl.when(~treated).then(None).otherwise(pl.col("revenue")).alias("control_blank"),
    )
    specs = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="treated_blank", type="mean", missing="skip"),
        MetricSpec(name="control_blank", type="mean", missing="skip"),
    ]
    out = all_methods(data, metrics=specs)
    out["planned"] = analyze(
        data,
        metrics=specs,
        plan=AnalysisPlan(primary="revenue", secondaries=("treated_blank", "control_blank")),
    )
    return out


# --------------------------------------------------------------------------------------
# cluster.*: a declared dependence cluster
# --------------------------------------------------------------------------------------


@call("cluster.spanning", "clusters that span arms, every method and metric kind")
def _() -> Any:
    return {
        f"{name}.{kind}": analyze(
            cohort(), metrics=METRIC_KINDS[kind], cluster="geo", reading={"run_options": by(name)}
        )
        for name in (*ADJUSTED, "unadjusted")
        for kind in METRIC_KINDS
    }


@call("cluster.arm_pure", "a rollout by whole clusters, every method and metric kind")
def _() -> Any:
    return {
        f"{name}.{kind}": analyze(
            rollout(),
            metrics=METRIC_KINDS[kind],
            design=observational(("geo_z",)),
            cluster="geo",
            reading={"run_options": by(name)},
        )
        for name in (*ADJUSTED, "unadjusted")
        for kind in METRIC_KINDS
    }


@call(
    "cluster.three_arms",
    "two treatments under a cluster: each row's own cluster count or the cohort's",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for label, frame, covariates in (
        ("arm_pure", rollout(90, 6, arms=THREE), ("geo_z",)),
        ("spanning", cohort(600, 2, arms=THREE), ("tenure",)),
    ):
        for name in (*ADJUSTED, "unadjusted"):
            out[f"{label}.{name}"] = analyze(
                frame,
                design=observational(covariates),
                cluster="geo",
                reading={"run_options": by(name)},
            )
            if name != "unadjusted":
                out[f"{label}.{name}.absolute"] = analyze(
                    frame,
                    design=observational(covariates),
                    cluster="geo",
                    reading={"run_options": {**by(name), "value_scale": {"revenue": "absolute"}}},
                )
        out[f"{label}.iptw.custom_learner"] = analyze(
            frame,
            design=observational(covariates),
            cluster="geo",
            reading={"run_options": by("iptw", propensity_learner=NanLogit)},
        )
        out[f"{label}.aipw.constant_outcome"] = analyze(
            frame,
            design=observational(covariates),
            cluster="geo",
            reading={"run_options": by("aipw", outcome_learner=Constant)},
        )
    return out


@call(
    "cluster.fewer_than_40", "the small-cluster advisory: 39, 40 and 41 clusters in the comparison"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for geos in (39, 40, 41):
        for name in (*ADJUSTED, "unadjusted"):
            out[f"clusters={geos}.{name}"] = analyze(
                rollout(geos, 10, seed=6),
                design=observational(("geo_z",)),
                cluster="geo",
                reading={"run_options": by(name)},
            )
    # Sixty clusters in the cohort, but a third treatment leaves each comparison forty.
    out["three_arms.cohort=60.comparison=40"] = analyze(
        rollout(60, 8, arms=THREE), design=observational(("geo_z",)), cluster="geo"
    )
    out["three_arms.cohort=60.comparison=40.aipw"] = analyze(
        rollout(60, 8, arms=THREE),
        design=observational(("geo_z",)),
        cluster="geo",
        reading={"run_options": by("aipw")},
    )
    return out


@call("cluster.too_few", "cluster support: one cluster per arm, two per arm, two spanning clusters")
def _() -> Any:
    frame = cohort(200, 3)
    treated = pl.col("variant") == "treatment"
    index = pl.int_range(pl.len())
    cases = {
        "one_per_arm": frame.with_columns(
            pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c")).alias("geo")
        ),
        "two_per_arm": frame.with_columns(
            (
                pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c"))
                + (index % 2).cast(pl.String)
            ).alias("geo")
        ),
        "three_per_arm": frame.with_columns(
            (
                pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c"))
                + (index % 3).cast(pl.String)
            ).alias("geo")
        ),
        "one_spanning": frame.with_columns(pl.lit("all").alias("geo")),
        "two_spanning": frame.with_columns((index % 2).cast(pl.String).alias("geo")),
        "one_treated_cluster_many_control": frame.with_columns(
            pl.when(treated).then(pl.lit("t")).otherwise(pl.col("geo")).alias("geo")
        ),
        "five_per_arm": frame.with_columns(
            (
                pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c"))
                + (index % 5).cast(pl.String)
            ).alias("geo")
        ),
        "six_per_arm": frame.with_columns(
            (
                pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c"))
                + (index % 6).cast(pl.String)
            ).alias("geo")
        ),
    }
    return {
        f"{label}.{name}": analyze(data, cluster="geo", reading={"run_options": by(name)})
        for label, data in cases.items()
        for name in (*ADJUSTED, "unadjusted")
    }


@call(
    "cluster.labels", "cluster labels: one per unit, integers, nulls, a label shared across types"
)
def _() -> Any:
    frame = cohort(300, 3)
    index = pl.int_range(pl.len())
    cases = {
        "none": (frame, {}),
        "one_per_unit": (frame.with_columns(pl.col("user_id").alias("geo")), {"cluster": "geo"}),
        "cluster_is_unit_column": (frame, {"cluster": "user_id"}),
        "integer_labels": (frame.with_columns((index % 50).alias("geo")), {"cluster": "geo"}),
        "null_label": (with_nulls(frame, "geo", 100), {"cluster": "geo"}),
        "absent_column": (frame, {"cluster": "region"}),
        "shuffled": (shuffled(frame), {"cluster": "geo"}),
    }
    return {
        f"{label}.{name}": analyze(data, reading={"run_options": by(name)}, **options)
        for label, (data, options) in cases.items()
        for name in ("iptw", "aipw", "dml")
    }


@call("cluster.gate", "trimming, missing-value policies and folds under a cluster")
def _() -> Any:
    out: dict[str, Any] = {}
    for name in ADJUSTED:
        out[f"trim.{name}"] = analyze(
            confounded(),
            design=observational(overlap="trim"),
            cluster="geo",
            reading={"run_options": by(name)},
        )
        out[f"complete_case.{name}"] = analyze(
            with_nulls(cohort(), "tenure", 6),
            design=observational(missing="complete-case"),
            cluster="geo",
            reading={"run_options": by(name)},
        )
        out[f"impute_indicator.{name}"] = analyze(
            with_nulls(cohort(), "tenure", 6),
            design=observational(missing="impute-indicator"),
            cluster="geo",
            reading={"run_options": by(name)},
        )
    out["trim.removes_whole_clusters"] = analyze(
        rollout(60, 8).with_columns(
            pl.when(pl.col("geo") < "geo006")
            .then(pl.col("geo_z") + 40)
            .otherwise(pl.col("geo_z"))
            .alias("geo_z")
        ),  # six geos far outside the others' support
        design=observational(("geo_z",), overlap="trim"),
        cluster="geo",
    )
    for folds in (2, 5, 30, 31):
        out[f"arm_pure.aipw.folds={folds}"] = analyze(
            rollout(60, 4),
            design=observational(("geo_z",)),
            cluster="geo",
            reading={"run_options": by("aipw", folds=folds)},
        )
    out["spanning.dml.folds=26"] = analyze(
        cohort(), cluster="geo", reading={"run_options": by("dml", folds=26)}
    )
    out["spanning.dml.folds=50"] = analyze(
        cohort(), cluster="geo", reading={"run_options": by("dml", folds=50)}
    )
    out["spanning.dml.folds=51"] = analyze(
        cohort(), cluster="geo", reading={"run_options": by("dml", folds=51)}
    )
    return out


@call(
    "cluster.folds",
    "cross-fit folds keep clusters whole: the rows each fit sees, pure and spanning",
)
def _() -> Any:
    return {
        "arm_pure.aipw": schedule(
            "aipw", rollout(20, 6), design=observational(("geo_z",)), binding={"cluster": "geo"}
        ),
        "arm_pure.aipw.shuffled": schedule(
            "aipw",
            shuffled(rollout(20, 6)),
            design=observational(("geo_z",)),
            binding={"cluster": "geo"},
        ),
        "spanning.dml": schedule("dml", cohort(120, 4, geos=12), binding={"cluster": "geo"}),
        "one_per_unit.aipw": schedule(
            "aipw",
            cohort(120, 4).with_columns(pl.col("user_id").alias("geo")),
            binding={"cluster": "geo"},
        ),
        "unclustered.aipw": schedule("aipw", cohort(120, 4)),
    }


@call("cluster.posterior", "posterior summaries and priors under a cluster, and without one")
def _() -> Any:
    return {
        "clustered": analyze(cohort(), cluster="geo", reading={"posteriors": True}),
        "unclustered": analyze(cohort(), reading={"posteriors": True}),
        "clustered.absolute": analyze(
            cohort(),
            cluster="geo",
            reading={"posteriors": True, "run_options": {"value_scale": {"revenue": "absolute"}}},
        ),
        "clustered.prior": {
            name: analyze(
                cohort(),
                cluster="geo",
                reading={"run_options": {**by(name), "prior": Normal(mu=0.0, sigma=0.1)}},
            )
            for name in (*ADJUSTED, "unadjusted")
        },
        "clustered.intervention_grain": {
            grain: analyze(cohort(), cluster="geo", intervention_grain=grain)
            for grain in ("unit", "cluster")
        },
    }


# --------------------------------------------------------------------------------------
# plan.*: roles, families, levels and margins (the decisions unit's options, observational rows)
# --------------------------------------------------------------------------------------


def catalog(n: int = 600, seed: int = 2, **options: Any) -> pl.DataFrame:
    """A cohort with three more mean outcomes of differing effect, for roles and families."""
    frame = cohort(n, seed, **options)
    rng = np.random.default_rng(seed + 100)
    treated = (frame["variant"] != "control").to_numpy().astype(float)
    tenure = frame["tenure"].to_numpy()
    return frame.with_columns(
        pl.Series("errors", 1.0 + 0.1 * tenure + 0.02 * treated + rng.normal(0, 0.5, n)),
        pl.Series("signups", 0.5 + 0.05 * tenure + 0.30 * treated + rng.normal(0, 0.4, n)),
        pl.Series("latency", 100 + 3 * tenure - 0.5 * treated + rng.normal(0, 5, n)),
    )


CATALOG = [
    MetricSpec(name="revenue", type="mean"),
    MetricSpec(name="errors", type="mean"),
    MetricSpec(name="signups", type="mean", preferred_direction="increase"),
    MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
    MetricSpec(name="converted", type="conversion"),
]
ROLES = AnalysisPlan(
    primary="revenue",
    secondaries=("errors", "signups", "converted"),
    guardrails=(ExperimentMetric(metric="latency", margin_abs=2.0),),
)


@call(
    "plan.roles",
    "a primary, a secondary family and a guardrail with an absolute margin, each method",
)
def _() -> Any:
    return {
        name: analyze(
            catalog(),
            metrics=CATALOG,
            plan=ROLES,
            reading={"run_options": by(name), "metadata": name == "iptw"},
        )
        for name in (*ADJUSTED, "unadjusted")
    }


@call(
    "plan.roles.three_arms",
    "the same roles with two treatments: the primary's level split across arms",
)
def _() -> Any:
    return {
        name: analyze(
            catalog(900, 2, arms=THREE),
            metrics=CATALOG,
            plan=ROLES,
            reading={"run_options": by(name)},
        )
        for name in ("iptw", "aipw", "dml")
    }


@call("plan.levels", "alpha and q at their defaults, typical values, both ends and outside them")
def _() -> Any:
    out: dict[str, Any] = {}
    for label, options in {
        "default": {},
        "alpha=0.1": {"alpha": 0.1},
        "alpha=0.01": {"alpha": 0.01},
        "alpha=1e-12": {"alpha": 1e-12},
        "alpha=0.999999": {"alpha": 0.999999},
        "alpha=0": {"alpha": 0.0},
        "alpha=1": {"alpha": 1.0},
        "q=0.05": {"q": 0.05},
        "q=1e-9": {"q": 1e-9},
        "q=0.999999": {"q": 0.999999},
        "q=0": {"q": 0.0},
        "q=1": {"q": 1.0},
    }.items():
        try:
            plan = AnalysisPlan(
                primary="revenue", secondaries=("errors", "signups", "converted"), **options
            )
        except Exception as error:
            out[label] = {"plan": {"$raised": raised(error)}}
            continue
        out[label] = analyze(catalog(), metrics=CATALOG[:3] + CATALOG[4:], plan=plan)
    return out


@call(
    "plan.alternative",
    "one-sided plans and preferred directions: the set a decision reads and the row shown",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for alternative in ("two-sided", "greater", "less"):
        plan = AnalysisPlan(
            primary="revenue", secondaries=("signups", "errors"), alternative=alternative
        )
        for name in (*ADJUSTED, "unadjusted"):
            out[f"{alternative}.{name}"] = analyze(
                catalog(), metrics=CATALOG[:3], plan=plan, reading={"run_options": by(name)}
            )
        out[f"{alternative}.iptw.absolute"] = analyze(
            catalog(),
            metrics=CATALOG[:3],
            plan=plan,
            reading={"run_options": {"value_scale": {"revenue": "absolute"}}},
        )
        out[f"{alternative}.weak_baseline"] = analyze(
            catalog().with_columns((pl.col("revenue") - 21.3).alias("revenue")),
            metrics=CATALOG[:3],
            plan=plan,
        )
    return out


def pick(*names: str) -> list[MetricSpec]:
    """The catalog's metrics of those names, in catalog order."""
    return [spec for spec in CATALOG if spec.name in names]


@call("plan.margins", "absolute margins on guardrails and primaries; relative margins are refused")
def _() -> Any:
    def planned(metrics: list[MetricSpec], plan: Callable[[], dict[str, Any]]) -> Any:
        try:
            built = AnalysisPlan(**plan())
        except Exception as error:
            return {"plan": {"$raised": raised(error)}}
        return {
            name: analyze(catalog(), metrics=metrics, plan=built, reading={"run_options": by(name)})
            for name in ("iptw", "aipw", "dml", "unadjusted")
        }

    def guard(metric: str, **margin: Any) -> Callable[[], dict[str, Any]]:
        return lambda: {
            "primary": "revenue",
            "guardrails": (ExperimentMetric(metric=metric, **margin),),
        }

    guarded = pick("revenue", "latency")
    return {
        "guardrail.margin_abs": planned(guarded, guard("latency", margin_abs=2.0)),
        "guardrail.margin_abs.tight": planned(guarded, guard("latency", margin_abs=0.01)),
        "guardrail.margin_abs.zero": planned(guarded, guard("latency", margin_abs=0.0)),
        "guardrail.margin_abs.negative": planned(guarded, guard("latency", margin_abs=-1.0)),
        "guardrail.margin_abs.increase_metric": planned(
            pick("revenue", "signups"), guard("signups", margin_abs=0.5)
        ),
        "guardrail.margin_abs.no_direction": planned(
            pick("revenue", "errors"), guard("errors", margin_abs=0.5)
        ),
        "guardrail.margin": planned(guarded, guard("latency", margin=0.05)),
        "guardrail.both_margins": planned(guarded, guard("latency", margin=0.05, margin_abs=2.0)),
        "guardrail.no_margin": planned(
            guarded, lambda: {"primary": "revenue", "guardrails": ("latency",)}
        ),
        "primary.margin_abs": planned(
            pick("signups", "latency"),
            lambda: {"primary": ExperimentMetric(metric="signups", margin_abs=0.1)},
        ),
        "primary.margin": planned(
            pick("signups", "latency"),
            lambda: {"primary": ExperimentMetric(metric="signups", margin=0.02)},
        ),
        "primary.margin_abs.no_direction": planned(
            guarded, lambda: {"primary": ExperimentMetric(metric="revenue", margin_abs=0.5)}
        ),
        "secondary.margin": planned(
            pick("revenue", "latency", "signups"),
            lambda: {
                "primary": "revenue",
                "secondaries": (ExperimentMetric(metric="latency", margin=0.02), "signups"),
            },
        ),
        "secondary.margin_abs": planned(
            pick("revenue", "latency", "signups"),
            lambda: {
                "primary": "revenue",
                "secondaries": (ExperimentMetric(metric="latency", margin_abs=2.0), "signups"),
            },
        ),
    }


@call(
    "plan.margins.absolute_scale", "a margin on a metric reported on the absolute scale is refused"
)
def _() -> Any:
    metrics = pick("revenue", "latency", "signups")
    guarded = AnalysisPlan(
        primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin_abs=2.0),)
    )
    return {
        "margin_metric_absolute": analyze(
            catalog(),
            metrics=metrics,
            plan=guarded,
            reading={"run_options": {"value_scale": {"latency": "absolute"}}},
        ),
        "other_metric_absolute": analyze(
            catalog(),
            metrics=metrics,
            plan=guarded,
            reading={"run_options": {"value_scale": {"revenue": "absolute"}}},
        ),
        "one_sided_plan_absolute": analyze(
            catalog(),
            metrics=metrics,
            plan=AnalysisPlan(primary="signups", alternative="greater"),
            reading={"run_options": {"value_scale": {"signups": "absolute"}}},
        ),
    }


@call(
    "plan.family",
    "the secondary family: selection, re-estimation at the FCR level, sensitivity rows",
)
def _() -> Any:
    frame = catalog()
    names = ("errors", "signups", "converted", "latency")
    out: dict[str, Any] = {}
    for q in (0.001, 0.1, 0.5):
        plan = AnalysisPlan(primary="revenue", secondaries=names, q=q)
        for name in ("iptw", "aipw", "dml", "unadjusted"):
            out[f"q={q!r}.{name}"] = analyze(
                frame, metrics=CATALOG, plan=plan, reading={"run_options": by(name)}
            )
    out["with_sensitivity_methods"] = analyze(
        frame,
        metrics=CATALOG,
        plan=AnalysisPlan(primary="revenue", secondaries=names),
        reading={"run_options": by("aipw", "iptw", "unadjusted"), "metadata": True},
    )
    out["one_sided"] = analyze(
        frame,
        metrics=CATALOG,
        plan=AnalysisPlan(primary="revenue", secondaries=names, alternative="greater"),
    )
    out["absolute_members"] = analyze(
        frame,
        metrics=CATALOG,
        plan=AnalysisPlan(primary="revenue", secondaries=names),
        reading={"run_options": {"value_scale": {"errors": "absolute", "signups": "absolute"}}},
    )
    out["three_arms"] = analyze(
        catalog(900, 2, arms=THREE),
        metrics=CATALOG,
        plan=AnalysisPlan(primary="revenue", secondaries=names),
    )
    out["single_secondary"] = analyze(
        frame,
        metrics=pick("revenue", "signups"),
        plan=AnalysisPlan(primary="revenue", secondaries=("signups",)),
    )
    out["derived_secondaries"] = analyze(
        frame, metrics=CATALOG, plan=AnalysisPlan(primary="revenue")
    )
    out["secondaries_do_not_match"] = analyze(
        frame, metrics=CATALOG, plan=AnalysisPlan(primary="revenue", secondaries=("signups",))
    )
    out["secondaries_only"] = analyze(
        frame, metrics=CATALOG[1:4], plan=AnalysisPlan(secondaries=("errors", "signups", "latency"))
    )
    out["clustered"] = analyze(
        frame,
        metrics=CATALOG,
        cluster="geo",
        plan=AnalysisPlan(primary="revenue", secondaries=names),
    )
    return out


@call(
    "plan.family.gaps", "a family member with no values in an arm keeps its slot; a refused member"
)
def _() -> Any:
    frame = catalog(900, 2, arms=THREE)
    blank_b = frame.with_columns(
        pl.when(pl.col("variant") == "treat_b")
        .then(None)
        .otherwise(pl.col("errors"))
        .alias("errors")
    )
    blank_control = frame.with_columns(
        pl.when(pl.col("variant") == "control")
        .then(None)
        .otherwise(pl.col("errors"))
        .alias("errors")
    )
    flat = frame.with_columns(pl.lit(1.0).alias("errors"))
    specs = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="errors", type="mean", missing="skip"),
        MetricSpec(name="signups", type="mean"),
    ]
    plan = AnalysisPlan(primary="revenue", secondaries=("errors", "signups"))
    out: dict[str, Any] = {}
    for label, data in (
        ("member_blank_in_one_treatment", blank_b),
        ("member_blank_in_control", blank_control),
        ("member_without_variance", flat),
    ):
        for name in ("iptw", "aipw", "unadjusted"):
            out[f"{label}.{name}"] = analyze(
                data, metrics=specs, plan=plan, reading={"run_options": by(name)}
            )
    return out


@call(
    "plan.ratios",
    "ratio metrics beside supported ones: skipped with a warning, or refused at entry",
)
def _() -> Any:
    frame = cohort()
    mixed = [*MEAN, *RATIO, *CONVERSION]
    return {
        "undeclared_plan": analyze(frame, metrics=mixed),
        "undeclared_plan.unadjusted_sensitivity": analyze(
            frame, metrics=mixed, reading={"run_options": by("iptw", "unadjusted")}
        ),
        "ratio_primary": analyze(frame, metrics=mixed, plan=AnalysisPlan(primary="order_rate")),
        "ratio_secondary_family": analyze(
            frame,
            metrics=mixed,
            plan=AnalysisPlan(primary="revenue", secondaries=("order_rate", "converted")),
        ),
        "ratio_guardrail": analyze(
            frame,
            metrics=[
                *MEAN,
                MetricSpec(
                    name="order_rate",
                    type="ratio",
                    numerator="orders",
                    denominator="sessions",
                    preferred_direction="increase",
                ),
            ],
            plan=AnalysisPlan(
                primary="revenue",
                guardrails=(ExperimentMetric(metric="order_rate", margin_abs=0.1),),
            ),
        ),
        "ratio_unadjusted_on_metric": analyze(
            frame,
            metrics=[
                *MEAN,
                MetricSpec(
                    name="order_rate",
                    type="ratio",
                    numerator="orders",
                    denominator="sessions",
                    decision_method=Method(name="unadjusted"),
                ),
            ],
            plan=AnalysisPlan(primary="revenue", secondaries=("order_rate",)),
            reading={"run_options": {}},
        ),
        "ratio_unadjusted_decision_adjusted_sensitivity.family": analyze(
            frame,
            metrics=[
                *MEAN,
                *CONVERSION,
                MetricSpec(
                    name="order_rate",
                    type="ratio",
                    numerator="orders",
                    denominator="sessions",
                    decision_method=Method(name="unadjusted"),
                    sensitivity_methods=(Method(name="iptw"),),
                ),
            ],
            plan=AnalysisPlan(primary="revenue"),
        ),
        "only_ratios.adjusted": analyze(frame, metrics=RATIO),
        "only_ratios.adjusted_with_unadjusted_sensitivity": analyze(
            frame, metrics=RATIO, reading={"run_options": by("aipw", "unadjusted")}
        ),
        "ratio_sensitivity_adjusted": analyze(
            frame, metrics=mixed, reading={"run_options": by("unadjusted", "iptw", "aipw", "dml")}
        ),
    }


@call(
    "plan.selection",
    "run(metrics=...), exploratory metrics and estimands narrowing an observational readout",
)
def _() -> Any:
    frame = catalog()
    plan = AnalysisPlan(primary="revenue")
    requests: dict[str, dict[str, Any]] = {
        "metrics=primary": {"metrics": ["revenue"]},
        "metrics=one_secondary": {"metrics": ["errors"]},
        "metrics=two": {"metrics": ["errors", "revenue"]},
        "metrics=unknown": {"metrics": ["profit"]},
        "metrics=empty": {"metrics": []},
        "exploratory": {"exploratory_metrics": ["latency"]},
        "estimands=ate": {"estimands": ["ate"]},
        "estimands=plr_slope": {"estimands": ["plr_slope"]},
        "estimands=itt": {"estimands": ["itt"]},
        "estimands=late": {"estimands": ["late"]},
        "population=triggered": {"population": "triggered"},
    }
    return {
        label: analyze(frame, metrics=CATALOG, plan=plan, reading={"run_options": request})
        for label, request in requests.items()
    }


# --------------------------------------------------------------------------------------
# prior.*: informative priors (the Bayesian unit's option, on observational rows)
# --------------------------------------------------------------------------------------


@call(
    "prior.normal",
    "an informative Normal prior under each method and scale: separate posterior fields",
)
def _() -> Any:
    prior = Normal(mu=0.0, sigma=0.05)
    out: dict[str, Any] = {}
    for name in (*ADJUSTED, "unadjusted"):
        for kind in ("mean", "conversion"):
            out[f"{name}.{kind}"] = analyze(
                cohort(),
                metrics=METRIC_KINDS[kind],
                reading={"run_options": {**by(name), "prior": prior}, "posteriors": True},
            )
        if name != "unadjusted":
            out[f"{name}.absolute"] = analyze(
                cohort(),
                reading={
                    "run_options": {
                        **by(name),
                        "prior": Normal(mu=0.0, sigma=2.0),
                        "value_scale": {"revenue": "absolute"},
                    },
                    "posteriors": True,
                },
            )
    out["three_arms.aipw"] = analyze(
        cohort(600, 2, arms=THREE),
        reading={"run_options": {**by("aipw"), "prior": prior}, "posteriors": True},
    )
    out["trim.iptw"] = analyze(
        confounded(),
        design=observational(overlap="trim"),
        reading={"run_options": {"prior": prior}, "posteriors": True},
    )
    out["declared_on_metric"] = analyze(
        cohort(),
        metrics=[MetricSpec(name="revenue", type="mean", prior=prior)],
        reading={"posteriors": True},
    )
    out["prior=None"] = analyze(
        cohort(), reading={"run_options": {"prior": None}, "posteriors": True}
    )
    return out


@call("prior.weak_baseline", "a prior refuses a control mean within four standard errors of zero")
def _() -> Any:
    frame = cohort()
    prior = Normal(mu=0.0, sigma=0.5)
    out: dict[str, Any] = {}
    for shift in (20.0, 20.6, 20.9, 21.3, 22.5):
        data = frame.with_columns((pl.col("revenue") - shift).alias("revenue"))
        for name in ADJUSTED:
            out[f"shift={shift!r}.{name}"] = analyze(
                data, reading={"run_options": {**by(name), "prior": prior}}
            )
    out["shift=21.3.iptw.absolute"] = analyze(
        frame.with_columns((pl.col("revenue") - 21.3).alias("revenue")),
        reading={
            "run_options": {
                "prior": Normal(mu=0.0, sigma=2.0),
                "value_scale": {"revenue": "absolute"},
            }
        },
    )
    return out


@call(
    "prior.threshold",
    "the weak-baseline guard within a part in a billion of four standard errors, both sides",
)
def _() -> Any:
    frame = cohort()
    probe = analyze(frame)
    reference = probe["rows"][0]["row"]["relative_confidence_set"]["reference"]
    mean = float(reference["c"].removeprefix("float:"))
    error = math.sqrt(float(reference["var_c"].removeprefix("float:")))
    prior = Normal(mu=0.0, sigma=0.5)
    out: dict[str, Any] = {"control_mean": mean, "control_error": error}
    # Shifting every outcome moves the control mean and leaves its standard error in place.
    for label, target in (
        ("at", 4.0 * error),
        ("outside", math.nextafter(4.0 * error, math.inf) * (1 + 1e-9)),
        ("inside", 4.0 * error * (1 - 1e-9)),
    ):
        data = frame.with_columns((pl.col("revenue") - (mean - target)).alias("revenue"))
        out[label] = analyze(data, reading={"run_options": {"prior": prior}})
    return out


@call("prior.unsupported", "prior types and method mixes an observational readout refuses")
def _() -> Any:
    def built(make: Callable[[], Any]) -> Any:
        try:
            return make()
        except Exception as error:
            return error

    priors: dict[str, Callable[[], Any]] = {
        "student_t": lambda: StudentTPrior(nu=4.0, scale=0.05),
        "mixture": lambda: MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.05), sigmas=(0.02, 0.05)),
        "relative_normal": lambda: RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.05)),
        "normal_zero_sigma": lambda: Normal(mu=0.0, sigma=0.0),
        "normal_huge_sigma": lambda: Normal(mu=0.0, sigma=1e6),
        "not_a_prior": lambda: 0.05,
    }
    out: dict[str, Any] = {}
    for label, make in priors.items():
        prior = built(make)
        if isinstance(prior, Exception):
            out[label] = {"prior": {"$raised": raised(prior)}}
            continue
        for name in ("iptw", "unadjusted"):
            out[f"{label}.{name}"] = analyze(
                cohort(), reading={"run_options": {**by(name), "prior": prior}}
            )
    normal = Normal(mu=0.0, sigma=0.05)
    out["adjusted_with_unadjusted_sensitivity"] = analyze(
        cohort(), reading={"run_options": {**by("iptw", "unadjusted"), "prior": normal}}
    )
    out["adjusted_with_adjusted_sensitivity"] = analyze(
        cohort(), reading={"run_options": {**by("iptw", "aipw", "dml"), "prior": normal}}
    )
    out["mixed_scales"] = analyze(
        cohort(),
        metrics=BOTH,
        reading={"run_options": {"prior": normal, "value_scale": {"revenue": "absolute"}}},
    )
    out["all_absolute_two_metrics"] = analyze(
        cohort(),
        metrics=BOTH,
        reading={
            "run_options": {
                "prior": normal,
                "value_scale": {"revenue": "absolute", "converted": "absolute"},
            }
        },
    )
    out["all_relative_two_metrics"] = analyze(
        cohort(), metrics=BOTH, reading={"run_options": {"prior": normal}}
    )
    out["ratio_beside_mean"] = analyze(
        cohort(), metrics=[*MEAN, *RATIO], reading={"run_options": {"prior": normal}}
    )
    out["per_metric_priors_on_two_scales"] = analyze(
        cohort(),
        metrics=[
            MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=2.0)),
            MetricSpec(name="converted", type="conversion", prior=normal),
        ],
        reading={"run_options": {"value_scale": {"revenue": "absolute"}}},
    )
    out["metric_prior_with_unadjusted_sensitivity"] = analyze(
        cohort(),
        metrics=[
            MetricSpec(
                name="revenue",
                type="mean",
                prior=normal,
                decision_method=Method(name="aipw"),
                sensitivity_methods=(Method(name="unadjusted"),),
            )
        ],
    )
    return out


# --------------------------------------------------------------------------------------
# combo.*: other units' features under an observational design
# --------------------------------------------------------------------------------------


@call("combo.quantile", "a quantile metric under an observational design: each documented refusal")
def _() -> Any:
    frame = catalog()
    median = MetricSpec(
        name="latency", type="quantile", quantile=0.5, preferred_direction="decrease"
    )
    plain_median = MetricSpec(name="revenue", type="quantile", quantile=0.5)

    def attempted(
        metrics: list[MetricSpec], plan: Callable[[], Any] | None = None, **reading: Any
    ) -> Any:
        try:
            built = None if plan is None else plan()
        except Exception as error:
            return {"plan": {"$raised": raised(error)}}
        binding = {} if built is None else {"plan": built}
        return analyze(frame, metrics=metrics, reading=reading, **binding)

    return {
        "two_sided": attempted([plain_median]),
        "two_sided.each_method": {
            name: attempted([plain_median], run_options=by(name))
            for name in (*ADJUSTED, "unadjusted")
        },
        "beside_a_mean": attempted(
            [*MEAN[:0], MetricSpec(name="errors", type="mean"), plain_median]
        ),
        "planned_primary": attempted([plain_median], lambda: AnalysisPlan(primary="revenue")),
        "one_sided": attempted(
            [
                MetricSpec(
                    name="signups", type="quantile", quantile=0.5, preferred_direction="increase"
                )
            ],
            lambda: AnalysisPlan(primary="signups", alternative="greater"),
        ),
        "margin_abs": attempted(
            [*MEAN, median],
            lambda: AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin_abs=2.0),)
            ),
        ),
        "margin": attempted(
            [*MEAN, median],
            lambda: AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin=0.05),)
            ),
        ),
        "guardrail_without_margin": attempted(
            [*MEAN, median], lambda: AnalysisPlan(primary="revenue", guardrails=("latency",))
        ),
        "other_quantiles": {
            f"q={q!r}": attempted([MetricSpec(name="revenue", type="quantile", quantile=q)])
            for q in (0.1, 0.9)
        },
        "export_moments": attempted(
            [MetricSpec(name="errors", type="mean"), plain_median],
            then=lambda experiment, reader: _exported(experiment, reader),
        ),
        "clustered": analyze(frame, metrics=[plain_median], cluster="geo"),
    }


def _exported(experiment: Any, reader: Any) -> Any:
    """The rows ``export_moments`` writes for this binding."""
    with TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


@call(
    "combo.winsorization",
    "winsorized means: fixed cut-offs run and report their counts; percentiles refuse",
)
def _() -> Any:
    frame = cohort()

    def capped(**winsorization: Any) -> Any:
        try:
            spec = [MetricSpec(name="revenue", type="mean", winsorization=winsorization)]
        except Exception as error:
            return {"metric": {"$raised": raised(error)}}
        return all_methods(frame, metrics=spec)

    return {
        "upper_value": capped(upper_value=24.0),
        "both_values": capped(lower_value=16.0, upper_value=24.0),
        "upper_value_above_all": capped(upper_value=1e6),
        "upper_percentile": capped(upper_percentile=0.95),
        "both_percentiles": capped(lower_percentile=0.05, upper_percentile=0.95),
        "upper_value.three_arms": analyze(
            cohort(600, 2, arms=THREE),
            metrics=[MetricSpec(name="revenue", type="mean", winsorization={"upper_value": 24.0})],
            reading={"run_options": by("aipw", "iptw", "unadjusted")},
        ),
        "upper_value.clustered": {
            name: analyze(
                cohort(),
                metrics=[
                    MetricSpec(name="revenue", type="mean", winsorization={"upper_value": 24.0})
                ],
                cluster="geo",
                reading={"run_options": by(name)},
            )
            for name in ("iptw", "unadjusted")
        },
        "upper_value.absolute": analyze(
            frame,
            metrics=[MetricSpec(name="revenue", type="mean", winsorization={"upper_value": 24.0})],
            reading={"run_options": {"value_scale": {"revenue": "absolute"}}},
        ),
    }


@call(
    "combo.cuped",
    "CUPED asked of an observational design: by run option, on the metric, beside IPTW",
)
def _() -> Any:
    frame = cohort()

    def made(build: Callable[[], Any]) -> Any:
        try:
            return build()
        except Exception as error:
            return error

    out: dict[str, Any] = {}
    for label, build in {
        "cuped": lambda: Method.cuped(covariates="tenure"),
        "cuped_multicovariate": lambda: Method.cuped_multicovariate(
            covariates=["tenure", "plan_rank"]
        ),
    }.items():
        chosen = made(build)
        if isinstance(chosen, Exception):
            out[label] = {"method": {"$raised": raised(chosen)}}
            continue
        out[f"{label}.decision"] = analyze(
            frame, reading={"run_options": {"decision_method": chosen}}
        )
        out[f"{label}.sensitivity"] = analyze(
            frame,
            reading={
                "run_options": {
                    "decision_method": Method(name="iptw"),
                    "sensitivity_methods": [chosen],
                }
            },
        )
        out[f"{label}.on_metric"] = made(
            lambda c=chosen: analyze(
                frame, metrics=[MetricSpec(name="revenue", type="mean", decision_method=c)]
            )
        )
        if isinstance(out[f"{label}.on_metric"], Exception):
            out[f"{label}.on_metric"] = {"metric": {"$raised": raised(out[f"{label}.on_metric"])}}
        out[f"{label}.clustered"] = analyze(
            frame, cluster="geo", reading={"run_options": {"decision_method": chosen}}
        )
    return out


@call("combo.sequential", "sequential inference declared on an observational plan")
def _() -> Any:
    frame = catalog()
    out: dict[str, Any] = {}
    for kind in ("always_valid", "asymptotic_mean"):
        try:
            plan = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind=kind))
        except Exception as error:
            out[kind] = {"plan": {"$raised": raised(error)}}
            continue
        for name in ("iptw", "aipw", "dml", "unadjusted"):
            out[f"{kind}.{name}"] = analyze(
                frame,
                metrics=pick("revenue", "errors"),
                plan=plan,
                reading={"run_options": by(name)},
            )
        out[f"{kind}.conversion"] = analyze(
            frame,
            metrics=pick("converted", "errors"),
            plan=AnalysisPlan(primary="converted", inference=InferenceSpec(kind=kind)),
        )
    return out


@call("combo.views", "breakout, daily and as-of views of an observational readout")
def _() -> Any:
    frame = cohort()
    day = date(2025, 1, 10)
    panel = frame.with_columns(pl.lit(day).alias("date"))
    out: dict[str, Any] = {
        "breakout.declared_only": analyze(frame, breakouts=["tier"]),
        "breakout.view": analyze(
            frame, breakouts=["tier"], reading={"run_options": {"views": [View.breakout(())]}}
        ),
        "breakout.view.unadjusted": analyze(
            frame,
            breakouts=["tier"],
            reading={"run_options": {**by("unadjusted"), "views": [View.breakout(())]}},
        ),
        "breakout.covariate_is_breakout": analyze(
            frame, design=observational(("tenure", "tier")), breakouts=["tier"]
        ),
        "overall.view": analyze(frame, reading={"run_options": {"views": [View.overall()]}}),
    }
    for label, view in (("daily", View.daily), ("asof", View.asof)):
        for name in ("iptw", "unadjusted"):
            out[f"{label}.{name}"] = attempt(
                lambda v=view, n=name: analyze(
                    panel,
                    shape="panel",
                    date="date",
                    reading={"run_options": {**by(n), "views": [v()]}},
                )
            )
    return out


@call("combo.checks", "SRM, the health check and unit counts under an observational design")
def _() -> Any:
    def checks(experiment: Any, reader: Any) -> Any:
        return {
            "srm": attempt(lambda: srm(experiment, reader)),
            "srm.expected": attempt(
                lambda: srm(experiment, reader, expected={"control": 0.5, "treatment": 0.5})
            ),
            "health": attempt(lambda: health_check(experiment, reader).checks),
            "unit_counts": attempt(lambda: unit_counts(experiment, reader)),
        }

    return {
        "unclustered": analyze(cohort(), reading={"then": checks}),
        "clustered": analyze(cohort(), cluster="geo", reading={"then": checks}),
    }


@call(
    "combo.result_surfaces",
    "the other things a run returns: cells, the result frame, the design as declared",
)
def _() -> Any:
    experiment, reader = from_frame(
        cohort(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=BOTH,
        design=observational(("tenure", "tier")),
        plan=AnalysisPlan(primary="revenue"),
    )
    with reader:
        result = run(experiment, reader, **by("aipw", "iptw", "unadjusted"))
        return {
            "cells": attempt(lambda: result.cells),
            "to_frame": attempt(lambda: result.to_frame(backend="polars")),
            "readout_cells": attempt(lambda: result.readout().as_cells()),
            "experiment_design": attempt(lambda: experiment.design),
            "experiment_json_design": attempt(lambda: json.loads(experiment.to_json())["design"]),
        }


# --------------------------------------------------------------------------------------
# sensitivity.*: estimators.confounding_sensitivity
# --------------------------------------------------------------------------------------


def converting(
    n: int = 1200, seed: int = 21, *, harm: bool = False, **options: Any
) -> pl.DataFrame:
    """A cohort whose conversion effect is large enough to clear one (or, with ``harm``, lies
    below one)."""
    frame = cohort(n, seed, **options)
    rng = np.random.default_rng(seed + 7)
    treated = (frame["variant"] != "control").to_numpy()
    tenure = frame["tenure"].to_numpy()
    shift = -0.9 if harm else 0.9
    rate = 1 / (1 + np.exp(-(-1 + 0.4 * tenure + shift * treated)))
    return frame.with_columns(pl.Series("converted", (rng.random(n) < rate).astype(np.int64)))


THRESHOLDS = (1.0, 1.05, 1.5, 0.9, 0.5, 3.0)


@call("sensitivity.rows", "IPTW and AIPW conversion rows at several thresholds, benefit and harm")
def _() -> Any:
    return {
        label: analyze(
            data,
            metrics=CONVERSION,
            reading={"run_options": by("iptw", "aipw"), "sensitivity": THRESHOLDS},
        )
        for label, data in (
            ("benefit", converting()),
            ("harm", converting(harm=True)),
            ("no_clear_effect", cohort()),
        )
    }


@call(
    "sensitivity.threshold",
    "threshold_risk_ratio: default, the observed ratio itself, both ends, invalid values",
)
def _() -> Any:
    experiment, reader = from_frame(
        converting(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=CONVERSION,
        design=observational(),
    )
    with reader:
        (row,) = run(experiment, reader).readout()
        observed = 1.0 + row.lift.value
        lower = 1.0 + row.lift.lb
        upper = 1.0 + row.lift.ub
        out: dict[str, Any] = {
            "default": attempt(lambda: confounding_sensitivity(row)),
            "positional": attempt(lambda: confounding_sensitivity(row, 1.05)),
        }
        values: dict[str, Any] = {
            "at_observed": observed,
            "just_below_observed": math.nextafter(observed, 0.0),
            "just_above_observed": math.nextafter(observed, math.inf),
            "at_interval_lower": lower,
            "just_above_interval_lower": math.nextafter(lower, math.inf),
            "just_below_interval_lower": math.nextafter(lower, 0.0),
            "at_interval_upper": upper,
            "tiny": 1e-300,
            "smallest": 5e-324,
            "huge": 1e300,
            "largest": 1.7976931348623157e308,
            "zero": 0.0,
            "negative": -1.0,
            "infinite": math.inf,
            "nan": math.nan,
            "integer": 2,
            "true": True,
            "text": "1.05",
            "none": None,
        }
        for label, value in values.items():
            out[label] = attempt(
                lambda v=value: confounding_sensitivity(row, threshold_risk_ratio=v)
            )
    return out


@call(
    "sensitivity.eligibility",
    "rows the bound accepts and refuses: method, metric kind, scale, population",
)
def _() -> Any:
    frame = converting()

    def bound(label: str, **options: Any) -> Any:
        reading = dict(options.pop("reading", {}))
        return analyze(
            options.pop("frame", frame),
            metrics=options.pop("metrics", CONVERSION),
            reading={"sensitivity": (1.0, 1.05), **reading},
            **options,
        )

    return {
        "dml": bound("dml", reading={"run_options": by("dml")}),
        "unadjusted": bound("unadjusted", reading={"run_options": by("unadjusted")}),
        "mean_metric": bound("mean", metrics=MEAN),
        "absolute_scale": bound(
            "absolute", reading={"run_options": {"value_scale": {"converted": "absolute"}}}
        ),
        "trimmed": bound(
            "trimmed",
            frame=converting(strength=6.0),
            design=observational(overlap="trim"),
            reading={"run_options": by("iptw", "aipw")},
        ),
        "complete_case": bound(
            "complete_case",
            frame=with_nulls(frame, "tenure", 7),
            design=observational(missing="complete-case"),
        ),
        "clustered": bound("clustered", cluster="geo", reading={"run_options": by("iptw", "aipw")}),
        "three_arms": bound(
            "three_arms",
            frame=converting(1800, 22, arms=THREE),
            reading={"run_options": by("iptw", "aipw")},
        ),
        "one_sided_plan": bound(
            "one_sided",
            metrics=[
                MetricSpec(name="converted", type="conversion", preferred_direction="increase")
            ],
            plan=AnalysisPlan(primary="converted", alternative="greater"),
        ),
        "family_member": bound(
            "family",
            frame=converting().with_columns((pl.col("orders") > 0).cast(pl.Int64).alias("ordered")),
            metrics=[
                *MEAN,
                *CONVERSION,
                MetricSpec(name="ordered", type="conversion"),
            ],
            plan=AnalysisPlan(primary="revenue"),
        ),
        "control_never_converts": bound(
            "control_never",
            frame=frame.with_columns(
                pl.when(pl.col("variant") == "control")
                .then(0)
                .otherwise(pl.col("converted"))
                .alias("converted")
            ),
        ),
        "treatment_never_converts": bound(
            "treatment_never",
            frame=frame.with_columns(
                pl.when(pl.col("variant") == "treatment")
                .then(0)
                .otherwise(pl.col("converted"))
                .alias("converted")
            ),
        ),
        "no_variance": bound("no_variance", frame=frame.with_columns(pl.lit(1).alias("converted"))),
        # A handful of control conversions: the relative set is unbounded or in two pieces.
        "rare_control_conversions": {
            f"control_converts={kept}": bound(
                "rare",
                frame=frame.with_columns(
                    pl.when(
                        (pl.col("variant") == "control")
                        & (pl.col("converted").cum_sum().over("variant") > kept)
                    )
                    .then(0)
                    .otherwise(pl.col("converted"))
                    .alias("converted")
                ),
                reading={"sensitivity": (1.0, 1.05, 50.0, 0.5)},
            )
            for kept in (1, 2, 4, 8)
        },
        "rare_control_conversions.one_sided": {
            alternative: bound(
                "rare_one_sided",
                frame=frame.with_columns(
                    pl.when(
                        (pl.col("variant") == "control")
                        & (pl.col("converted").cum_sum().over("variant") > 2)
                    )
                    .then(0)
                    .otherwise(pl.col("converted"))
                    .alias("converted")
                ),
                plan=AnalysisPlan(primary="converted", alternative=alternative),
                reading={"sensitivity": (1.0, 1.05, 500.0, 0.5)},
            )
            for alternative in ("greater", "less")
        },
        "one_sided_family_members": {
            alternative: bound(
                "one_sided_family",
                frame=converting().with_columns(
                    (pl.col("orders") > 0).cast(pl.Int64).alias("ordered")
                ),
                metrics=[*MEAN, *CONVERSION, MetricSpec(name="ordered", type="conversion")],
                plan=AnalysisPlan(primary="revenue", alternative=alternative),
                reading={"sensitivity": (1.0, 1.05, 50.0, 0.5)},
            )
            for alternative in ("greater", "less")
        },
        "prior": bound("prior", reading={"run_options": {"prior": Normal(mu=0.0, sigma=0.5)}}),
        "winsorized_mean": bound(
            "winsorized",
            metrics=[MetricSpec(name="revenue", type="mean", winsorization={"upper_value": 24.0})],
        ),
    }


@call("sensitivity.other_rows", "rows from outside the feature, and things that are not rows")
def _() -> Any:
    frame = converting()
    randomized, reader = from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=CONVERSION,
        design=Randomized(control_group="control"),
    )
    with reader:
        (rct_row,) = run(randomized, reader).readout()
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=CONVERSION,
        design=observational(),
    )
    with reader:
        result = run(experiment, reader)
        (row,) = result.readout()
        return {
            "randomized_row": attempt(lambda: confounding_sensitivity(rct_row)),
            "row_without_metric_type": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"metric_type": None}))
            ),
            "row_marked_retention": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"metric_type": "retention"}))
            ),
            "row_marked_ratio": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"metric_type": "ratio"}))
            ),
            "row_marked_sequential": attempt(
                lambda: confounding_sensitivity(
                    row.model_copy(update={"inference": "always_valid"})
                )
            ),
            "row_marked_absolute": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"value_scale": "absolute"}))
            ),
            "row_marked_itt": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"estimand": "itt"}))
            ),
            "row_with_another_method_label": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"method": "matched"}))
            ),
            "row_without_snapshot": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"source_snapshot_id": None}))
            ),
            "row_without_lift": attempt(
                lambda: confounding_sensitivity(row.model_copy(update={"lift": None}))
            ),
            "row_dict": attempt(lambda: confounding_sensitivity(row.model_dump())),
            "none": attempt(lambda: confounding_sensitivity(None)),
            "readout": attempt(lambda: confounding_sensitivity(result.readout())),
            "effect": attempt(lambda: confounding_sensitivity(result.effects[0])),
            "result_surfaces": attempt(
                lambda: {
                    "as_cell": confounding_sensitivity(row, threshold_risk_ratio=1.05).as_cell(
                        created_at=datetime(2025, 1, 1, tzinfo=UTC)
                    ),
                    "json": json.loads(
                        confounding_sensitivity(row, threshold_risk_ratio=1.05).model_dump_json()
                    ),
                    "equal_at_same_threshold": confounding_sensitivity(row)
                    == confounding_sensitivity(row, threshold_risk_ratio=1.0),
                    "hashable": len({confounding_sensitivity(row), confounding_sensitivity(row)}),
                }
            ),
        }


# --------------------------------------------------------------------------------------
# An in-memory warehouse holding the same per-unit rows as events, and its definitions
# --------------------------------------------------------------------------------------

EXPOSED = datetime(2025, 1, 10, 9)
PROPERTY_TYPES = {
    pl.Float64: "float",
    pl.Int64: "int",
    pl.Boolean: "bool",
    pl.String: "string",
    pl.Date: "date",
}
# Identifiers a publication draws at random; a refusal's context is recorded without them.
ARTIFACT_IDENTIFIERS = ("artifact_id", "generation_id", "name", "relations", "manifest")


DIGEST = re.compile(r"^(sha256:)?[0-9a-f]{64}$")


PUBLICATION = re.compile(r"^artifact:[0-9a-f-]{36}:[0-9a-f-]{36}$")


def undigested(value: Any) -> Any:
    """A normalised artifact reading with what a publication draws at random taken out.

    A publication draws its artifact and generation identifiers at random. The snapshot and
    family digests of rows read back from it cover them, so every digest is written as a
    placeholder, a key naming the publication likewise, and families (which today's package
    orders by their digest) are put in the order of their content.
    """
    if isinstance(value, str):
        return "<digest of this publication>" if DIGEST.match(value) else value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            item = undigested(item)
            if key == "families" and isinstance(item, list):
                item = sorted(item, key=lambda family: json.dumps(family, sort_keys=True))
            out["artifact:<this publication>" if PUBLICATION.match(key) else key] = item
        return out
    if isinstance(value, list):
        return [undigested(item) for item in value]
    return value


def without_identifiers(thunk: Callable[[], Any]) -> Any:
    """``attempt`` for artifact calls: a refusal keeps its class, code and stable context."""
    try:
        return norm(thunk())
    except Exception as error:
        refusal = raised(error)
        for key in ARTIFACT_IDENTIFIERS:
            refusal.get("context", {}).pop(key, None)
        return {"$raised": refusal}


def events(
    units: pl.DataFrame,
    *,
    means: Sequence[str] = (),
    conversions: Sequence[str] = (),
    covariates: Sequence[str] = (),
    carried: Sequence[str] = (),
    history: bool = True,
    closing: Sequence[str] = (),
) -> pl.DataFrame:
    """One event table for ``units``: an exposure, covariate history and outcome events.

    A covariate's value in force is recorded fourteen days before exposure, only where the
    unit has one. With ``history`` an older value and a value recorded after exposure are
    added around it; neither is the unit's covariate. Every unit's last row, after the
    declared end, holds no covariate value unless the covariate is named in ``closing`` (then
    its value plus seven). ``carried`` columns (a cluster, a breakout) ride on every row of
    the unit.
    """
    base = units.select("user_id", *carried)
    blank = {
        "experiment_id": pl.lit(None, dtype=pl.String),
        "group_id": pl.lit(None, dtype=pl.String),
    }
    parts = [
        base.with_columns(
            event_at=pl.lit(EXPOSED),
            event=pl.lit("exposure"),
            experiment_id=pl.lit("exp"),
            group_id=units["variant"],
        ),
        # After the declared end, so every unit's window is observed.
        base.with_columns(
            *((units[name] + 7).alias(name) for name in closing),
            event_at=pl.lit(datetime(2025, 1, 25)),
            event=pl.lit("profile"),
            **blank,
        ),
    ]
    for name in covariates:
        value = units[name]
        text = value.dtype == pl.String
        held = base.with_columns(value.alias(name)).filter(pl.col(name).is_not_null())
        parts.append(
            held.with_columns(
                event_at=pl.lit(EXPOSED - timedelta(days=14)), event=pl.lit("profile"), **blank
            )
        )
        if history and (text or value.dtype.is_numeric()):
            for days, numeric_shift, label in ((-21, 100, "older"), (1, -100, "later")):
                parts.append(
                    held.with_columns(
                        (pl.lit(label) if text else pl.col(name) + numeric_shift).alias(name),
                        event_at=pl.lit(EXPOSED + timedelta(days=days)),
                        event=pl.lit("profile"),
                        **blank,
                    )
                )
    for name in means:
        parts.append(
            base.with_columns(units[name].alias(name))
            .filter(pl.col(name).is_not_null())
            .with_columns(
                event_at=pl.lit(EXPOSED + timedelta(hours=6)),
                event=pl.lit(f"purchase_{name}"),
                **blank,
            )
        )
    for name in conversions:
        parts.append(
            base.filter(units[name] == 1).with_columns(
                event_at=pl.lit(EXPOSED + timedelta(days=1)),
                event=pl.lit(f"purchase_{name}"),
                **blank,
            )
        )
    return pl.concat(parts, how="diagonal")


def definitions(
    units: pl.DataFrame,
    *,
    means: Sequence[str] = (),
    conversions: Sequence[str] = (),
    quantiles: Sequence[str] = (),
    covariates: Sequence[str] = (),
    plan: Mapping[str, Any],
    directions: Mapping[str, str] | None = None,
    cluster: str | None = None,
    design: Mapping[str, Any] | None = None,
    as_of: str = "pre_exposure",
    experiment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Warehouse definitions for ``events(units, ...)``: one fact source, one experiment."""
    directions = dict(directions or {})
    metrics: list[dict[str, Any]] = []
    for name in (*means, *quantiles):
        metric = {
            "name": name,
            "type": "quantile" if name in quantiles else "mean",
            "entity": "user_id",
            "fact": f"purchase_{name}",
            "aggregation": "sum",
        }
        if name in quantiles:
            metric["quantile"] = 0.5
        if name in directions:
            metric["preferred_direction"] = directions[name]
        metrics.append(metric)
    for name in conversions:
        metric = {
            "name": name,
            "type": "conversion",
            "entity": "user_id",
            "fact": f"purchase_{name}",
        }
        if name in directions:
            metric["preferred_direction"] = directions[name]
        metrics.append(metric)
    declared = {
        "mechanism": "observational",
        "covariates": [{"property": name, "source": "events"} for name in covariates],
    }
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
                    *(
                        {"name": f"purchase_{name}", "column": name}
                        for name in (*means, *quantiles)
                    ),
                    *({"name": f"purchase_{name}", "column": None} for name in conversions),
                ],
                "properties": [
                    {
                        "name": name,
                        "column": name,
                        "dtype": PROPERTY_TYPES[units.schema[name]],
                        "as_of": as_of,
                    }
                    for name in covariates
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": metrics,
        "experiments": [
            {
                "name": "exp",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": dict(plan),
                "design": declared if design is None else dict(design),
                **({} if cluster is None else {"cluster": cluster}),
                **dict(experiment or {}),
            }
        ],
    }


@contextmanager
def warehouse(table: pl.DataFrame) -> Iterator[Any]:
    """A fresh DuckDB database holding ``table`` as ``events``."""
    con = ibis.duckdb.connect()
    try:
        # One thread: with several, DuckDB returns unit rows in an order that changes from run
        # to run, and sums over them then differ in their last digits.
        con.raw_sql("SET threads = 1")
        con.create_table("events", obj=table.to_arrow())
        yield con
    finally:
        con.disconnect()


def refused(error: BaseException, directory: str) -> dict[str, Any]:
    """A binding refusal, with the temporary definitions directory written as ``<definitions>``."""
    places = {directory, str(Path(directory).resolve())}

    def placed(value: Any) -> Any:
        if isinstance(value, str):
            for place in places:
                value = value.replace(place, "<definitions>")
            return value
        if isinstance(value, dict):
            return {key: placed(item) for key, item in value.items()}
        if isinstance(value, list):
            return [placed(item) for item in value]
        return value

    return {"$raised": placed(raised(error))}


def bound(con: Any, declared: Mapping[str, Any] | str, directory: str) -> Any:
    """Write the definitions (a mapping as JSON, which YAML reads) and bind the experiment."""
    text = declared if isinstance(declared, str) else json.dumps(declared, indent=1)
    Path(directory, "definitions.yaml").write_text(text, encoding="utf-8")
    return from_definitions(directory, con, experiment_name="exp")


def adopted(con: Any, experiment: Any, reader: Any) -> Any:
    """Publish the binding as a unit-day artifact in ``con`` and reopen it."""
    context = artifact_context(experiment, reader)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    requests = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
    ref = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
    return from_unit_day_artifact(store, ref, expected_context=context)


# --------------------------------------------------------------------------------------
# ingress.*: the same per-unit rows through every public way data comes in
# --------------------------------------------------------------------------------------

DIRECTIONS = {"errors": "decrease", "signups": "increase"}


def frame_plan(plan: Mapping[str, Any]) -> AnalysisPlan:
    """The dataframe paths' plan for a definitions plan mapping."""
    options = {k: v for k, v in plan.items() if k not in ("primary", "secondaries", "guardrails")}
    if "primary" in plan:
        options["primary"] = plan["primary"]
    if "secondaries" in plan:
        options["secondaries"] = tuple(plan["secondaries"])
    if "guardrails" in plan:
        options["guardrails"] = tuple(ExperimentMetric(**entry) for entry in plan["guardrails"])
    return AnalysisPlan(**options)


def every_path(
    units: pl.DataFrame,
    *,
    means: Sequence[str] = (),
    conversions: Sequence[str] = (),
    quantiles: Sequence[str] = (),
    covariates: Sequence[str] = ("tenure",),
    plan: Mapping[str, Any],
    design: Observational | None = None,
    cluster: str | None = None,
    reading: Mapping[str, Any] | None = None,
    paths: Sequence[str] = ("summary", "panel", "definitions", "artifact", "moments", "switchback"),
    history: bool = True,
    moments_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One declaration read through each named path, on the same per-unit rows.

    The dataframe paths bind ``design`` (the default adjustment set over ``covariates``
    unless given); definitions declare only the covariates, so they and the artifact always
    carry the default missing-value policy and gate.
    """
    design = observational(covariates) if design is None else design
    reading = dict(reading or {})
    specs = [
        *(
            MetricSpec(name=name, type="mean", preferred_direction=DIRECTIONS.get(name))
            for name in means
        ),
        *(
            MetricSpec(
                name=name, type="quantile", quantile=0.5, preferred_direction=DIRECTIONS.get(name)
            )
            for name in quantiles
        ),
        *(MetricSpec(name=name, type="conversion") for name in conversions),
    ]
    carried = () if cluster is None else (cluster,)
    binding: dict[str, Any] = {"metrics": specs, "design": design}
    if cluster is not None:
        binding["cluster"] = cluster
    out: dict[str, Any] = {}

    def planned() -> AnalysisPlan:
        return frame_plan(plan)

    if "summary" in paths:
        out["summary"] = attempt(lambda: analyze(units, plan=planned(), reading=reading, **binding))
    if "panel" in paths:
        out["panel"] = attempt(
            lambda: analyze(
                units.with_columns(pl.lit(date(2025, 1, 10)).alias("date")),
                shape="panel",
                date="date",
                plan=planned(),
                reading=reading,
                **binding,
            )
        )
    if "definitions" in paths or "artifact" in paths:
        declared = definitions(
            units,
            means=means,
            conversions=conversions,
            quantiles=quantiles,
            covariates=covariates,
            plan=plan,
            directions=DIRECTIONS,
            cluster=cluster,
        )
        table = events(
            units,
            means=(*means, *quantiles),
            conversions=conversions,
            covariates=covariates,
            carried=carried,
            history=history,
        )
        if "definitions" in paths:
            with warehouse(table) as con, TemporaryDirectory() as directory:
                try:
                    experiment, reader = bound(con, declared, directory)
                except Exception as error:
                    out["definitions"] = {"bind": refused(error, directory)}
                else:
                    out["definitions"] = read(experiment, reader, **reading)
        if "artifact" in paths:
            with warehouse(table) as con, TemporaryDirectory() as directory:
                try:
                    experiment, reader = bound(con, declared, directory)
                    with reader:
                        again, reopened = adopted(con, experiment, reader)
                except Exception as error:
                    out["artifact"] = {"bind": refused(error, directory)}
                else:
                    out["artifact"] = undigested(read(again, reopened, **reading))
    if "moments" in paths:
        out["moments"] = attempt(
            lambda: replayed(
                units, specs, design, planned(), cluster, {**reading, **dict(moments_options or {})}
            )
        )
    if "switchback" in paths:
        out["switchback"] = attempt(lambda: switchback_bound(specs, design))
    return out


def switchback_bound(specs: list[MetricSpec], design: Any) -> Any:
    """Bind a small switchback panel (two stores, six five-period cycles) under ``design``."""
    rng = np.random.default_rng(41)
    rows = []
    for store in ("s1", "s2"):
        for block in range(6):
            control_position = int(rng.integers(0, 5))
            for position in range(5):
                rows.append(
                    {
                        "store": store,
                        "block": block,
                        "position": position,
                        "variant": "control" if position == control_position else "treatment",
                        "tenure": float(rng.normal()),
                        **{spec.name: float(rng.normal(20, 2)) for spec in specs},
                    }
                )
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="block",
        period="position",
        group="variant",
        metrics=specs,
        identification=design,
        assignment=SwitchbackAssignment(
            periods_per_cycle=5,
            sequence=FixedCountOrder(treated_periods=4, independence_unit="shared_block"),
            window=SwitchbackWindow(
                washout_steps=1, observation_steps=1, carryover_order=0, burnout_steps=0
            ),
        ),
    )


def replayed(
    units: pl.DataFrame,
    specs: list[MetricSpec],
    design: Observational,
    plan: AnalysisPlan,
    cluster: str | None,
    reading: Mapping[str, Any],
) -> dict[str, Any]:
    """Export the summary binding's moments and read them back through ``from_moments``."""
    out: dict[str, Any] = {}
    binding = {} if cluster is None else {"cluster": cluster}
    experiment, reader = from_frame(
        units,
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=specs,
        design=design,
        plan=plan,
        **binding,
    )
    with reader, TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        try:
            export_moments(experiment, reader, path)
        except Exception as error:
            return {"export": {"$raised": raised(error)}}
        rows = pq.read_table(path).to_pylist()
    out["exported_rows"] = len(rows)
    try:
        experiment, reader = from_moments(rows, metrics=specs, design=design, plan=plan)
    except Exception as error:
        out["bind"] = {"$raised": raised(error)}
        return out
    return {**out, **read(experiment, reader, **reading)}


def ingress_units(n: int = 240, seed: int = 31, **options: Any) -> pl.DataFrame:
    """Three arms with mean, conversion and covariate columns for every path."""
    return catalog(n, seed, arms=THREE, strength=0.5, **options)


ROLE_PLAN = {
    "primary": "revenue",
    "secondaries": ["signups"],
    "guardrails": [{"metric": "errors", "margin_abs": 1.0}],
}


@call(
    "ingress.iptw", "IPTW on a numeric covariate, a primary and two secondaries, through every path"
)
def _() -> Any:
    return every_path(
        ingress_units(),
        means=("revenue", "errors", "signups"),
        plan={"primary": "revenue", "secondaries": ["errors", "signups"]},
        reading={"metadata": True},
    )


@call("ingress.aipw_dml", "AIPW deciding with DML beside it, through every path")
def _() -> Any:
    return every_path(
        ingress_units(),
        means=("revenue", "errors"),
        plan={"primary": "revenue", "secondaries": ["errors"]},
        reading={"run_options": by("aipw", "dml")},
    )


@call(
    "ingress.categorical",
    "a string covariate beside a numeric one, each adjusted method, every path",
)
def _() -> Any:
    return {
        name: every_path(
            ingress_units(),
            means=("revenue",),
            conversions=("converted",),
            covariates=("tenure", "tier"),
            plan={"primary": "revenue", "secondaries": ["converted"]},
            reading={"run_options": by(name)},
        )
        for name in ADJUSTED
    }


@call(
    "ingress.categorical_nulls",
    "null categories under each missing-value policy: frames honour it, the warehouse refuses",
)
def _() -> Any:
    units = with_nulls(ingress_units(480), "tier", 4)
    out: dict[str, Any] = {}
    for policy in ("refuse", "impute-indicator", "pattern", "complete-case"):
        out[policy] = every_path(
            units,
            means=("revenue",),
            covariates=("tenure", "tier"),
            plan={"primary": "revenue"},
            design=observational(("tenure", "tier"), missing=policy),
            paths=("summary", "panel", "definitions", "artifact", "moments")
            if policy == "refuse"
            else ("summary", "panel", "moments"),
            history=False,
        )
    out["numeric_nulls"] = every_path(
        with_nulls(ingress_units(), "tenure", 4),
        means=("revenue",),
        plan={"primary": "revenue"},
        paths=("summary", "panel", "definitions", "artifact"),
        history=False,
    )
    return out


@call("ingress.roles", "a primary, a secondary and a guardrail with an absolute margin, every path")
def _() -> Any:
    return every_path(
        ingress_units(),
        means=("revenue", "errors", "signups"),
        plan=ROLE_PLAN,
        reading={"metadata": True},
    )


@call(
    "ingress.weight_diagnostics",
    "IPTW and AIPW weight diagnostics on mean and conversion rows, every path",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for name in ("iptw", "aipw"):
        out[f"{name}.mean"] = every_path(
            ingress_units(),
            means=("revenue",),
            plan={"primary": "revenue"},
            reading={"run_options": by(name)},
            paths=("summary", "panel", "definitions", "artifact", "moments"),
        )
        out[f"{name}.conversion"] = every_path(
            ingress_units(),
            conversions=("converted",),
            plan={"primary": "converted"},
            reading={"run_options": by(name)},
            paths=("summary", "panel", "definitions", "artifact", "moments"),
        )
    return out


@call(
    "ingress.clustered",
    "a declared cluster: cluster-grain weights and cluster counts, each method, every path",
)
def _() -> Any:
    return {
        name: every_path(
            ingress_units(),
            means=("revenue",),
            plan={"primary": "revenue"},
            cluster="geo",
            reading={"run_options": by(name)},
            paths=("summary", "panel", "definitions", "artifact", "moments"),
        )
        for name in (*ADJUSTED, "unadjusted")
    }


@call(
    "ingress.sensitivity",
    "the omitted-confounder bound on IPTW and AIPW conversion rows, every path",
)
def _() -> Any:
    return every_path(
        converting(600, 23, arms=THREE, strength=0.5),
        conversions=("converted",),
        plan={"primary": "converted"},
        reading={"run_options": by("iptw", "aipw"), "sensitivity": (1.0, 1.05)},
    )


@call(
    "ingress.unadjusted_family",
    "unadjusted conversion rows of a secondary family, every path, moments included",
)
def _() -> Any:
    units = converting(600, 23, arms=THREE, strength=0.5).with_columns(
        (pl.col("orders") > 0).cast(pl.Int64).alias("ordered")
    )
    return every_path(
        units,
        means=("revenue",),
        conversions=("converted", "ordered"),
        plan={"primary": "revenue", "secondaries": ["converted", "ordered"]},
        reading={"run_options": by("unadjusted"), "metadata": True},
    )


@call(
    "ingress.quantile",
    "quantile requests under an observational design: the refusal each path gives",
)
def _() -> Any:
    units = ingress_units()
    out: dict[str, Any] = {}
    cases: dict[str, dict[str, Any]] = {
        "two_sided": {"quantiles": ("revenue",), "plan": {"primary": "revenue"}},
        "margin_abs": {
            "means": ("revenue",),
            "quantiles": ("errors",),
            "plan": {"primary": "revenue", "guardrails": [{"metric": "errors", "margin_abs": 1.0}]},
        },
        "margin": {
            "means": ("revenue",),
            "quantiles": ("errors",),
            "plan": {"primary": "revenue", "guardrails": [{"metric": "errors", "margin": 0.05}]},
        },
        "one_sided": {
            "quantiles": ("signups",),
            "plan": {"primary": "signups", "alternative": "greater"},
        },
        "guardrail_without_margin": {
            "means": ("revenue",),
            "quantiles": ("errors",),
            "plan": {"primary": "revenue", "guardrails": [{"metric": "errors"}]},
        },
    }
    for label, case in cases.items():
        out[label] = every_path(units, **case)
    out["mean_guardrail.margin"] = every_path(
        units,
        means=("revenue", "errors"),
        plan={"primary": "revenue", "guardrails": [{"metric": "errors", "margin": 0.05}]},
        paths=("summary", "panel", "definitions", "moments"),
    )
    return out


@call(
    "ingress.moments",
    "saved moments under an observational design: what refuses and what still runs",
)
def _() -> Any:
    units = ingress_units()
    out: dict[str, Any] = {}
    for label, options in {
        "default": {},
        "iptw": by("iptw"),
        "aipw": by("aipw"),
        "dml": by("dml"),
        "unadjusted": by("unadjusted"),
        "unadjusted_with_iptw_sensitivity": by("unadjusted", "iptw"),
        "iptw_with_unadjusted_sensitivity": by("iptw", "unadjusted"),
        "iptw.absolute": {**by("iptw"), "value_scale": {"revenue": "absolute"}},
    }.items():
        out[label] = every_path(
            units,
            means=("revenue",),
            conversions=("converted",),
            covariates=("tenure", "tier"),
            plan={"primary": "revenue", "secondaries": ["converted"]},
            reading={"run_options": options},
            paths=("moments",),
        )
    return out


@call(
    "ingress.panel", "one row per unit per day: outcomes summed, covariates constant, the refusals"
)
def _() -> Any:
    units = cohort(300, 3).with_columns(pl.col("revenue").round(2))
    first, second = date(2025, 1, 10), date(2025, 1, 11)
    # Halves that add back exactly: an integer number of cents on each day.
    cents = (pl.col("revenue") * 100).round().cast(pl.Int64)
    two_days = pl.concat(
        [
            units.with_columns(((cents // 2) / 100).alias("revenue"), pl.lit(first).alias("date")),
            units.with_columns(
                ((cents - cents // 2) / 100).alias("revenue"),
                pl.lit(0).cast(pl.Int64).alias("converted"),
                pl.lit(second).alias("date"),
            ),
        ]
    )
    drifting = two_days.with_columns(
        pl.when((pl.col("date") == second) & (pl.col("user_id") < "u0003"))
        .then(pl.col("tenure") + 1)
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    relabelled = two_days.with_columns(
        pl.when((pl.col("date") == second) & (pl.col("user_id") < "u0003"))
        .then(pl.lit("other"))
        .otherwise(pl.col("tier"))
        .alias("tier")
    )
    gap = two_days.with_columns(
        pl.when((pl.col("date") == second) & (pl.col("user_id") < "u0003"))
        .then(None)
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    panel = {"shape": "panel", "date": "date"}
    both = [*MEAN, *CONVERSION]
    out: dict[str, Any] = {
        "summary": all_methods(units, metrics=both, design=observational(("tenure", "tier"))),
        "two_days": all_methods(
            two_days, metrics=both, design=observational(("tenure", "tier")), **panel
        ),
        "two_days.shuffled": all_methods(
            shuffled(two_days), metrics=both, design=observational(("tenure", "tier")), **panel
        ),
        "covariate_varies": analyze(drifting, **panel),
        "category_varies": analyze(relabelled, design=observational(("tenure", "tier")), **panel),
        "covariate_missing_on_one_day": analyze(gap, **panel),
        "covariate_varies.unadjusted": analyze(
            drifting, reading={"run_options": by("unadjusted")}, **panel
        ),
        "windowed_mean": analyze(
            two_days.with_columns(pl.lit(first).alias("exposed")),
            metrics=[MetricSpec(name="revenue", type="mean", window_days=1)],
            exposure_date="exposed",
            **panel,
        ),
        "windowed_mean.unadjusted": analyze(
            two_days.with_columns(pl.lit(first).alias("exposed")),
            metrics=[MetricSpec(name="revenue", type="mean", window_days=1)],
            exposure_date="exposed",
            reading={"run_options": by("unadjusted")},
            **panel,
        ),
        "retention": attempt(
            lambda: analyze(
                two_days.with_columns(pl.lit(first).alias("exposed")),
                metrics=[MetricSpec(name="converted", type="retention", threshold_days=1)],
                exposure_date="exposed",
                **panel,
            )
        ),
        "clustered": analyze(two_days, cluster="geo", **panel),
        "three_arms.aipw": analyze(
            cohort(450, 3, arms=THREE).with_columns(pl.lit(first).alias("date")),
            reading={"run_options": by("aipw")},
            **panel,
        ),
        "missing_policy.impute_indicator": analyze(
            with_nulls(units, "tenure", 6).with_columns(pl.lit(first).alias("date")),
            design=observational(missing="impute-indicator"),
            **panel,
        ),
        "trim": analyze(
            confounded().with_columns(pl.lit(first).alias("date")),
            design=observational(overlap="trim"),
            **panel,
        ),
    }
    return out


@call(
    "ingress.definitions.declarations",
    "warehouse covariate declarations: static, undeclared, dated, tuned in YAML",
)
def _() -> Any:
    units = ingress_units().with_columns(
        (pl.date(2024, 1, 1) + pl.duration(days=pl.col("plan_rank"))).alias("joined")
    )

    def edited(
        change: Callable[[dict[str, Any]], None] | None = None,
        covariates: Sequence[str] = ("tenure",),
        **options: Any,
    ) -> Any:
        try:
            table = events(units, means=("revenue",), covariates=covariates, history=False)
            mapping = definitions(
                units,
                means=("revenue",),
                covariates=covariates,
                plan={"primary": "revenue"},
                **options,
            )
            if change is not None:
                change(mapping)
        except Exception as error:
            return {"declare": {"$raised": raised(error)}}
        with warehouse(table) as con, TemporaryDirectory() as directory:
            try:
                experiment, reader = bound(con, mapping, directory)
            except Exception as error:
                return {"bind": refused(error, directory)}
            return read(experiment, reader)

    def declared(covariates: Sequence[str] = ("tenure",), **options: Any) -> Any:
        return edited(None, covariates, **options)

    def design_of(mapping: dict[str, Any]) -> dict[str, Any]:
        return mapping["experiments"][0]["design"]

    def source_of(mapping: dict[str, Any]) -> dict[str, Any]:
        return mapping["fact_sources"][0]

    return {
        "pre_exposure": declared(),
        "static": declared(as_of="static"),
        "event_time": declared(as_of="event_time"),
        "integer_and_boolean": declared(("plan_rank", "is_new")),
        "string": declared(("tier",)),
        "date_property": declared(("joined",)),
        "source_omitted": edited(
            lambda m: design_of(m).update(covariates=[{"property": "tenure"}])
        ),
        "bare_name": edited(lambda m: design_of(m).update(covariates=["tenure"])),
        "undeclared_property": edited(
            lambda m: design_of(m).update(covariates=[{"property": "age", "source": "events"}])
        ),
        "unknown_source": edited(
            lambda m: design_of(m).update(covariates=[{"property": "tenure", "source": "users"}])
        ),
        "no_covariates": edited(lambda m: design_of(m).update(covariates=[])),
        "covariates_absent": edited(lambda m: design_of(m).pop("covariates")),
        "duplicate_covariate": edited(
            lambda m: design_of(m).update(
                covariates=[{"property": "tenure", "source": "events"}] * 2
            )
        ),
        "missing_in_yaml": edited(lambda m: design_of(m).update(missing="impute-indicator")),
        "gate_in_yaml": edited(lambda m: design_of(m).update(gate={"overlap": "trim"})),
        "adjustment_in_yaml": edited(
            lambda m: design_of(m).update(adjustment={"covariates": ["tenure"]})
        ),
        "allocation_beside_design": edited(
            lambda m: m["experiments"][0].update(
                allocation={"control": 0.5, "treat_a": 0.25, "treat_b": 0.25}
            )
        ),
        "allocation_scheme_beside_design": edited(
            lambda m: m["experiments"][0].update(allocation_scheme="independent")
        ),
        "property_column_absent": edited(
            lambda m: source_of(m)["properties"][0].update(column="tenure_days")
        ),
        "property_typed_string_holding_numbers": edited(
            lambda m: source_of(m)["properties"][0].update(dtype="string")
        ),
        "property_typed_int_holding_floats": edited(
            lambda m: source_of(m)["properties"][0].update(dtype="int")
        ),
    }


@call(
    "ingress.definitions.covariate_history",
    "which recorded value is a unit's covariate: latest before exposure, or none",
)
def _() -> Any:
    units = ingress_units()
    index = pl.int_range(pl.len())

    def run_on(table: pl.DataFrame, **options: Any) -> Any:
        mapping = definitions(
            units,
            means=("revenue",),
            covariates=("tenure",),
            plan={"primary": "revenue"},
            **options,
        )
        with warehouse(table) as con, TemporaryDirectory() as directory:
            try:
                experiment, reader = bound(con, mapping, directory)
            except Exception as error:
                return {"bind": refused(error, directory)}
            return read(experiment, reader)

    plain = events(units, means=("revenue",), covariates=("tenure",), history=False)
    full = events(units, means=("revenue",), covariates=("tenure",))
    # For one unit in eight the value in force is recorded as null over an older value.
    nulled = full.with_columns(
        pl.when(
            (pl.col("event_at") == EXPOSED - timedelta(days=14))
            & (pl.col("user_id").str.slice(1).cast(pl.Int64) % 8 == 0)
        )
        .then(None)
        .otherwise(pl.col("tenure"))
        .alias("tenure")
    )
    # A value stamped at the very instant of exposure.
    at_exposure = pl.concat(
        [
            plain,
            units.select("user_id").with_columns(
                event_at=pl.lit(EXPOSED),
                event=pl.lit("profile"),
                tenure=units["tenure"] + 50,
            ),
        ],
        how="diagonal",
    )
    only_after = events(units, means=("revenue",), covariates=()).pipe(
        lambda table: pl.concat(
            [
                table,
                units.select("user_id").with_columns(
                    event_at=pl.lit(EXPOSED + timedelta(days=1)),
                    event=pl.lit("profile"),
                    tenure=units["tenure"],
                ),
            ],
            how="diagonal",
        )
    )
    del index
    stamped_last = events(units, means=("revenue",), covariates=("tenure",), closing=("tenure",))
    return {
        "single_value": run_on(plain),
        "static.single_value": run_on(plain, as_of="static"),
        "value_on_the_last_row": run_on(stamped_last),
        "static.value_on_the_last_row": run_on(stamped_last, as_of="static"),
        "with_older_and_later_values": run_on(full),
        "static.with_older_and_later_values": run_on(full, as_of="static"),
        "null_over_an_older_value": run_on(nulled),
        "value_at_the_instant_of_exposure": run_on(at_exposure),
        "only_recorded_after_exposure": run_on(only_after),
        "static.only_recorded_after_exposure": run_on(only_after, as_of="static"),
    }


@call(
    "ingress.artifact.covariate_named_x",
    "a published artifact whose covariate is named x (a reserved working column)",
)
def _() -> Any:
    units = ingress_units().rename({"tenure": "x"})
    return every_path(
        units,
        means=("revenue",),
        covariates=("x",),
        plan={"primary": "revenue"},
        paths=("summary", "definitions", "artifact"),
    )


@call(
    "ingress.definitions.views",
    "breakout, daily and as-of views of a warehouse observational experiment",
)
def _() -> Any:
    units = ingress_units()
    table = events(units, means=("revenue",), covariates=("tenure",))
    mapping = definitions(
        units, means=("revenue",), covariates=("tenure",), plan={"primary": "revenue"}
    )
    out: dict[str, Any] = {}
    for label, views in {
        "overall": [View.overall()],
        "breakout": [View.breakout(())],
        "daily": [View.daily()],
        "asof": [View.asof()],
        "overall_and_daily": [View.overall(), View.daily()],
    }.items():
        for name in ("iptw", "unadjusted"):
            with warehouse(table) as con, TemporaryDirectory() as directory:
                try:
                    experiment, reader = bound(con, mapping, directory)
                except Exception as error:
                    out[f"{label}.{name}"] = {"bind": refused(error, directory)}
                    continue
                out[f"{label}.{name}"] = read(
                    experiment, reader, run_options={**by(name), "views": views}
                )
    return out


# --------------------------------------------------------------------------------------
# backend.*: each dataframe library, in and out
# --------------------------------------------------------------------------------------


@call("backend.libraries", "polars, pandas and pyarrow frames in; the readout table out in each")
def _() -> Any:
    frame = cohort(300, 3)
    given = {"polars": frame, "pandas": frame.to_pandas(), "pyarrow": frame.to_arrow()}
    out: dict[str, Any] = {}
    for source, data in given.items():
        for target in ("polars", "pandas", "pyarrow"):
            out[f"{source}->{target}"] = analyze(
                data,
                metrics=BOTH,
                design=observational(("tenure", "tier", "is_new")),
                reading={"run_options": by("aipw", "iptw", "dml", "unadjusted"), "backend": target},
            )
    out["polars.lazy"] = attempt(lambda: analyze(frame.lazy()))
    out["rows_of_dicts"] = attempt(lambda: analyze(frame.to_dicts()))
    out["unknown_output"] = analyze(frame, reading={"backend": "spark"})
    return out


@call("backend.panel", "the panel shape from each library")
def _() -> Any:
    frame = cohort(300, 3).with_columns(pl.lit(date(2025, 1, 10)).alias("date"))
    given = {"polars": frame, "pandas": frame.to_pandas(), "pyarrow": frame.to_arrow()}
    return {
        source: analyze(
            data,
            shape="panel",
            date="date",
            design=observational(("tenure", "tier")),
            reading={"run_options": by("aipw"), "backend": source},
        )
        for source, data in given.items()
    }


@call("backend.missing", "how each library's missing values reach the missing-value policy")
def _() -> Any:
    frame = with_nulls(with_nulls(cohort(300, 3), "tenure", 6), "tier", 6, offset=1)
    pandas = frame.to_pandas()
    given = {
        "polars": frame,
        "pandas.nan_and_none": pandas,
        "pandas.nullable": pandas.convert_dtypes(),
        "pyarrow": frame.to_arrow(),
    }
    return {
        f"{source}.{policy}": analyze(
            data, design=observational(("tenure", "tier"), missing=policy)
        )
        for source, data in given.items()
        for policy in ("refuse", "impute-indicator", "complete-case", "pattern")
    }


# --------------------------------------------------------------------------------------
# state.*: a published artifact read back
# --------------------------------------------------------------------------------------


@call(
    "state.artifact.sequence",
    "bind, read, publish, reopen, read twice, drop the generation, read once more",
)
def _() -> Any:
    units = ingress_units()
    table = events(
        units, means=("revenue",), conversions=("converted",), covariates=("tenure", "tier")
    )
    mapping = definitions(
        units,
        means=("revenue",),
        conversions=("converted",),
        covariates=("tenure", "tier"),
        plan={"primary": "revenue", "secondaries": ["converted"]},
    )
    out: dict[str, Any] = {}

    def rows(experiment: Any, reader: Any, **options: Any) -> Any:
        return undigested(
            attempt(lambda: [reading(row) for row in run(experiment, reader, **options).readout()])
        )

    with warehouse(table) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, mapping, directory)
        with reader:
            out["1.definitions.read"] = rows(experiment, reader)
            context = artifact_context(experiment, reader)
            store = WarehouseArtifactStore(con, schema_name="artifacts")
            catalog_entries = unit_day_artifact_extension_catalog(context)
            out["2.extension_catalog"] = attempt(
                lambda: sorted(
                    (entry.request.kind, getattr(entry.request, "property_name", None))
                    for entry in catalog_entries
                )
            )
            ref = publish_unit_day_artifact(experiment, reader, store)
            out["2.published_without_requests"] = True
        reopened, artifact_reader = from_unit_day_artifact(store, ref, expected_context=context)
        with artifact_reader:
            out["3.artifact.read"] = rows(reopened, artifact_reader)
            out["4.artifact.read_again.aipw"] = rows(reopened, artifact_reader, **by("aipw", "dml"))
            out["4.design_carried"] = attempt(lambda: reopened.design)
            # The source rows change after publication: the artifact does not see it.
            con.raw_sql(
                "UPDATE events SET revenue = revenue + 1000 WHERE event = 'purchase_revenue'"
            )
            out["5.after_source_changed.artifact"] = rows(reopened, artifact_reader)
        again, live_reader = bound(con, mapping, directory)
        with live_reader:
            out["5.after_source_changed.definitions"] = rows(again, live_reader)
        # A second reader on the same generation, then the generation is dropped.
        second, second_reader = from_unit_day_artifact(store, ref, expected_context=context)
        with second_reader:
            out["6.second_reader.read"] = rows(second, second_reader)
            store.drop_generation(ref.artifact_id, ref.generation_id)
            out["7.after_drop.open_reader"] = rows(second, second_reader)
        out["7.after_drop.reopen"] = without_identifiers(
            lambda: from_unit_day_artifact(store, ref, expected_context=context)
        )
    return out


@call(
    "state.artifact.refusals",
    "reopening with another experiment's context, an edited relation, a wrong reference",
)
def _() -> Any:
    units = ingress_units()
    table = events(units, means=("revenue",), covariates=("tenure", "tier"))
    one = definitions(
        units, means=("revenue",), covariates=("tenure",), plan={"primary": "revenue"}
    )
    two = definitions(
        units, means=("revenue",), covariates=("tenure", "tier"), plan={"primary": "revenue"}
    )
    out: dict[str, Any] = {}

    with warehouse(table) as con, TemporaryDirectory() as first, TemporaryDirectory() as other:
        experiment, reader = bound(con, one, first)
        with reader:
            context = artifact_context(experiment, reader)
            store = WarehouseArtifactStore(con, schema_name="artifacts")
            ref = publish_unit_day_artifact(experiment, reader, store)
        wider, wider_reader = bound(con, two, other)
        with wider_reader:
            wider_context = artifact_context(wider, wider_reader)
        out["context_of_another_adjustment_set"] = without_identifiers(
            lambda: from_unit_day_artifact(store, ref, expected_context=wider_context)
        )
        out["context_missing"] = without_identifiers(
            lambda: from_unit_day_artifact(store, ref, expected_context=None)
        )
        out["reference_of_another_generation"] = without_identifiers(
            lambda: from_unit_day_artifact(
                store,
                ref.model_copy(update={"generation_id": ref.artifact_id}),
                expected_context=context,
            )
        )
        # A covariate relation edited after publication.
        relations = [
            name
            for name in con.list_tables(database="artifacts")
            if "covariate" in name or "cov" in name
        ]
        out["covariate_relations_published"] = len(relations)
        for name in relations:
            columns = con.table(name, database="artifacts").columns
            numeric = [c for c in columns if c not in ("unit_id", "user_id") and "value" in c]
            for column in numeric[:1]:
                con.raw_sql(f'UPDATE artifacts."{name}" SET "{column}" = "{column}" + 1')
        try:
            again, again_reader = from_unit_day_artifact(store, ref, expected_context=context)
        except Exception as error:
            refusal = raised(error)
            for key in ARTIFACT_IDENTIFIERS:
                refusal.get("context", {}).pop(key, None)
            out["edited_relation.reopen"] = {"$raised": refusal}
        else:
            with again_reader:
                out["edited_relation.read"] = without_identifiers(
                    lambda: [reading(row) for row in run(again, again_reader).readout()]
                )
    return out


# --------------------------------------------------------------------------------------
# directed.*: cases added for what the calls above reach only once, or not at all
# --------------------------------------------------------------------------------------


@call(
    "directed.family_member_without_treatment_values",
    "a two-arm family member with no treated values, under each method",
)
def _() -> Any:
    frame = cohort(300, 3)
    treated = pl.col("variant") == "treatment"
    data = frame.with_columns(
        pl.when(treated).then(None).otherwise(pl.col("revenue")).alias("treated_blank"),
        pl.when(~treated).then(None).otherwise(pl.col("revenue")).alias("control_blank"),
    )
    specs = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="treated_blank", type="mean", missing="skip"),
        MetricSpec(name="control_blank", type="mean", missing="skip"),
    ]
    plan = AnalysisPlan(primary="revenue")
    out = {
        name: analyze(data, metrics=specs, plan=plan, reading={"run_options": by(name)})
        for name in (*ADJUSTED, "unadjusted")
    }
    out["with_sensitivity_methods"] = analyze(
        data, metrics=specs, plan=plan, reading={"run_options": by("aipw", "iptw", "unadjusted")}
    )
    out["three_arms.with_sensitivity_methods"] = analyze(
        cohort(600, 2, arms=THREE).with_columns(
            pl.when(pl.col("variant") == "treat_b")
            .then(None)
            .otherwise(pl.col("revenue"))
            .alias("treated_blank"),
            pl.col("revenue").alias("control_blank"),
        ),
        metrics=specs,
        plan=plan,
        reading={"run_options": by("iptw", "unadjusted")},
    )
    return out


@call(
    "directed.cluster.no_variance",
    "outcomes without variance, and at extreme scales, under a declared cluster",
)
def _() -> Any:
    frame = cohort(300, 3)
    treated = pl.col("variant") == "treatment"
    cases = {
        "same_everywhere": frame.with_columns(pl.lit(5.0).alias("revenue")),
        "zero_everywhere": frame.with_columns(pl.lit(0.0).alias("revenue")),
        "constant_per_arm": frame.with_columns(
            pl.when(treated).then(6.0).otherwise(5.0).alias("revenue")
        ),
        "zero_control": frame.with_columns(
            pl.when(treated).then(pl.col("revenue")).otherwise(0.0).alias("revenue")
        ),
        "scale=1e160": frame.with_columns((pl.col("revenue") * 1e160).alias("revenue")),
        "scale=1e-300": frame.with_columns((pl.col("revenue") * 1e-300).alias("revenue")),
        "scale=5e306": frame.with_columns((pl.col("revenue") * 5e306).alias("revenue")),
    }
    out = {label: all_methods(data, cluster="geo") for label, data in cases.items()}
    pure = rollout(40, 6)
    out["arm_pure.same_everywhere"] = all_methods(
        pure.with_columns(pl.lit(5.0).alias("revenue")),
        design=observational(("geo_z",)),
        cluster="geo",
    )
    out["arm_pure.constant_per_arm"] = all_methods(
        pure.with_columns(pl.when(treated).then(6.0).otherwise(5.0).alias("revenue")),
        design=observational(("geo_z",)),
        cluster="geo",
    )
    out["conversion.none_convert"] = all_methods(
        frame.with_columns(pl.lit(0).alias("converted")), metrics=CONVERSION, cluster="geo"
    )
    out["conversion.all_convert"] = all_methods(
        frame.with_columns(pl.lit(1).alias("converted")), metrics=CONVERSION, cluster="geo"
    )
    out["ratio.zero_numerator"] = analyze(
        frame.with_columns(pl.lit(0).alias("orders")),
        metrics=RATIO,
        cluster="geo",
        reading={"run_options": by("unadjusted")},
    )
    return out


@call(
    "directed.outcome_scale_at_the_limit",
    "outcomes just inside the largest finite value: influences that overflow",
)
def _() -> Any:
    frame = cohort(300, 3)
    return {
        f"scale={scale!r}": all_methods(
            frame.with_columns((pl.col("revenue") * scale).alias("revenue"))
        )
        for scale in (1e306, 5e306, 6e306)
    }


@call(
    "directed.cluster.unadjusted_leverage",
    "clustered unadjusted comparisons where one cluster holds most of an arm",
)
def _() -> Any:
    frame = cohort(300, 3)
    index = pl.int_range(pl.len())
    treated = pl.col("variant") == "treatment"
    cases = {
        # Most treated units sit in one cluster that also holds a few controls.
        "dominant_treated_cluster": frame.with_columns(
            pl.when(treated & (index % 10 != 0))
            .then(pl.lit("big"))
            .when(~treated & (index % 25 == 0))
            .then(pl.lit("big"))
            .otherwise(pl.col("geo"))
            .alias("geo")
        ),
        "dominant_cluster_both_arms": frame.with_columns(
            pl.when(index % 10 != 0).then(pl.lit("big")).otherwise(pl.col("geo")).alias("geo")
        ),
        "two_spanning_unequal": frame.with_columns(
            pl.when(index % 5 == 0).then(pl.lit("small")).otherwise(pl.lit("big")).alias("geo")
        ),
        "two_spanning_equal": frame.with_columns((index % 2).cast(pl.String).alias("geo")),
        "three_spanning": frame.with_columns((index % 3).cast(pl.String).alias("geo")),
        "half_of_each_arm_in_one_cluster": frame.with_columns(
            pl.when(pl.int_range(pl.len()).over("variant") % 2 == 0)
            .then(pl.lit("half"))
            .otherwise(pl.col("geo"))
            .alias("geo")
        ),
        "one_shared_cluster_rest_pure": frame.with_columns(
            pl.when(index < 20)
            .then(pl.lit("shared"))
            .otherwise(
                pl.when(treated).then(pl.lit("t")).otherwise(pl.lit("c"))
                + (index % 8).cast(pl.String)
            )
            .alias("geo")
        ),
    }
    out: dict[str, Any] = {}
    for label, data in cases.items():
        for kind in ("mean", "conversion", "ratio"):
            out[f"{label}.{kind}"] = analyze(
                data,
                metrics=METRIC_KINDS[kind],
                cluster="geo",
                reading={"run_options": by("unadjusted")},
            )
        out[f"{label}.iptw"] = analyze(data, cluster="geo")
    return out


@call(
    "directed.allow.after_the_probe",
    "allow learners that pass the NaN probe and fail on the data, and allow with trimming",
)
def _() -> Any:
    frame = cohort(600, 2, arms=THREE)
    # Tenure is known only for treat_b: the treat_a-versus-control fit sees a column of NaN.
    one_arm_knows = frame.with_columns(
        pl.when(pl.col("variant") == "treat_b")
        .then(pl.col("tenure"))
        .otherwise(None)
        .alias("tenure")
    )
    both_missing = with_nulls(with_nulls(cohort(), "tenure", 5), "plan_rank", 10)
    design = observational(("tenure", "plan_rank"), missing="allow")
    return {
        "column_empty_in_one_fit.iptw": analyze(
            one_arm_knows,
            design=design,
            reading={"run_options": by("iptw", propensity_learner=RaisesOnEmptyColumn)},
        ),
        "column_empty_in_one_fit.aipw": analyze(
            one_arm_knows,
            design=design,
            reading={
                "run_options": by(
                    "aipw", propensity_learner=NanLogit, outcome_learner=RaisesOnEmptyColumn
                )
            },
        ),
        "column_empty_in_one_fit.tolerant_learner": analyze(
            one_arm_knows,
            design=design,
            reading={"run_options": by("iptw", propensity_learner=NanLogit)},
        ),
        "row_empty.iptw": analyze(
            both_missing,
            design=design,
            reading={"run_options": by("iptw", propensity_learner=NanOnEmptyRow)},
        ),
        "row_empty.dml_outcome": analyze(
            both_missing,
            design=design,
            reading={
                "run_options": by("dml", propensity_learner=NanLogit, outcome_learner=NanOnEmptyRow)
            },
        ),
        "row_empty.tolerant_learner": analyze(
            both_missing,
            design=design,
            reading={"run_options": by("iptw", propensity_learner=NanLogit)},
        ),
        "then_trim": {
            name: analyze(
                with_nulls(confounded(), "tenure", 7),
                design=observational(("tenure", "plan_rank"), missing="allow", overlap="trim"),
                reading={"run_options": by(name, **NAN_LEARNERS[name])},
            )
            for name in ADJUSTED
        },
    }


@call(
    "directed.propensity_of_one",
    "a learner answering exactly one: with two treatments no arm propensity is defined",
)
def _() -> Any:
    return {
        "two_arms": analyze(cohort(), reading={"run_options": by("iptw", propensity_learner=Ones)}),
        "three_arms": analyze(
            cohort(600, 2, arms=THREE), reading={"run_options": by("iptw", propensity_learner=Ones)}
        ),
        "three_arms.trim": analyze(
            cohort(600, 2, arms=THREE),
            design=observational(overlap="trim"),
            reading={"run_options": by("aipw", propensity_learner=Ones)},
        ),
    }


@call(
    "directed.sensitivity.identity",
    "a sensitivity result without its parent identity, and its saved forms",
)
def _() -> Any:
    experiment, reader = from_frame(
        converting(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics=CONVERSION,
        design=observational(),
    )
    with reader:
        (row,) = run(experiment, reader).readout()
        result = confounding_sensitivity(row, threshold_risk_ratio=1.05)
        stamp = datetime(2025, 1, 1, tzinfo=UTC)
        return {
            "parent_identity": attempt(lambda: result.parent_identity),
            "as_cell": attempt(lambda: result.as_cell(created_at=stamp)),
            "as_cell.without_parent_identity": attempt(
                lambda: result.model_copy(update={"parent_identity": None}).as_cell(
                    created_at=stamp
                )
            ),
            "round_trip": attempt(
                lambda: type(result).model_validate_json(result.model_dump_json()) == result
            ),
            "dump": attempt(lambda: result.model_dump(mode="json")),
        }


@call(
    "directed.prior.nothing_estimable",
    "a prior over metrics that have no adjusted estimate, and a ratio beside it",
)
def _() -> Any:
    normal = Normal(mu=0.0, sigma=0.05)
    return {
        "only_ratio.unadjusted": analyze(
            cohort(), metrics=RATIO, reading={"run_options": {**by("unadjusted"), "prior": normal}}
        ),
        "ratio_unadjusted_beside_mean": analyze(
            cohort(),
            metrics=[
                MetricSpec(name="revenue", type="mean", decision_method=Method(name="unadjusted")),
                MetricSpec(
                    name="order_rate",
                    type="ratio",
                    numerator="orders",
                    denominator="sessions",
                    decision_method=Method(name="unadjusted"),
                ),
            ],
            reading={"run_options": {"prior": normal}},
        ),
    }


@call(
    "directed.views.registered",
    "breakout, daily and as-of views registered on the experiment before it is run",
)
def _() -> Any:
    day = date(2025, 1, 10)
    frame = cohort().with_columns(pl.lit(day).alias("date"))
    views = {
        "breakout": lambda: View.breakout((BreakoutIdentity("tier", source=None),)),
        "breakout_all": lambda: View.breakout(()),
        "daily": lambda: View.daily(),
        "asof": lambda: View.asof(),
    }
    designs = {
        "observational": observational(),
        "randomized": Randomized(control_group="control"),
    }
    out: dict[str, Any] = {}
    for shape in ("summary", "panel"):
        for design_label, design in designs.items():
            for view_label, make in views.items():
                for name in ("default", "unadjusted"):
                    if design_label == "randomized" and name == "unadjusted":
                        continue
                    label = f"{shape}.{design_label}.{view_label}.{name}"
                    binding: dict[str, Any] = {
                        "shape": shape,
                        "unit": "user_id",
                        "group": "variant",
                        "metrics": MEAN,
                        "design": design,
                        "breakouts": ["tier"],
                    }
                    if shape == "panel":
                        binding["date"] = "date"
                    try:
                        experiment, reader = from_frame(frame, **binding)
                    except Exception as error:
                        out[label] = {"bind": {"$raised": raised(error)}}
                        continue
                    try:
                        registered = experiment.with_views(make())
                    except Exception as error:
                        reader.close()
                        out[label] = {"with_views": {"$raised": raised(error)}}
                        continue
                    with reader:
                        try:
                            result = run(
                                registered, reader, **({} if name == "default" else by(name))
                            )
                        except Exception as error:
                            out[label] = {"run": {"$raised": raised(error)}}
                            continue
                        # A randomized experiment's views are another unit's: only that they ran.
                        out[label] = (
                            {"ran": True}
                            if design_label == "randomized"
                            else {
                                "readout": attempt(
                                    lambda r=result: r.readout().to_frame(backend="polars")
                                )
                            }
                        )
    return out


@call(
    "directed.checks.planning_baseline",
    "the planning baseline of a control arm under an observational design",
)
def _() -> Any:
    def baseline(experiment: Any, reader: Any) -> Any:
        return {
            "revenue": attempt(lambda: planning_baseline(experiment, reader, "revenue")),
            "converted": attempt(lambda: planning_baseline(experiment, reader, "converted")),
        }

    return analyze(cohort(), metrics=BOTH, reading={"then": baseline})


@call(
    "directed.moments.quantile_over_scalar",
    "a quantile declared over a mean's saved moments, and its views",
)
def _() -> Any:
    units = cohort()
    design = observational()
    experiment, reader = from_frame(
        units, shape="summary", unit="user_id", group="variant", metrics=MEAN, design=design
    )
    with reader, TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        rows = pq.read_table(path).to_pylist()
    median = [MetricSpec(name="revenue", type="quantile", quantile=0.5)]
    out: dict[str, Any] = {}
    for label, options in {
        "run": {},
        "run.unadjusted": by("unadjusted"),
        "breakout_view": {"views": [View.breakout((BreakoutIdentity("tier", source=None),))]},
        "daily_view": {"views": [View.daily()]},
    }.items():
        try:
            again, replay = from_moments(rows, metrics=median, design=design)
        except Exception as error:
            out[label] = {"bind": {"$raised": raised(error)}}
            continue
        out[label] = read(again, replay, run_options=options)
    out["mean_over_the_same_moments.unadjusted"] = attempt(
        lambda: read(*from_moments(rows, metrics=MEAN, design=design), run_options=by("unadjusted"))
    )
    return out


@call(
    "directed.views.day_axis",
    "registered views where the source has days: a panel with exposure dates, and a warehouse",
)
def _() -> Any:
    first, second = date(2025, 1, 10), date(2025, 1, 11)
    base = cohort().with_columns(pl.lit(first).alias("exposed"))
    panel = pl.concat(
        [
            base.with_columns(pl.lit(first).alias("date")),
            base.with_columns(
                pl.lit(second).alias("date"), (pl.col("revenue") * 0.5).alias("revenue")
            ),
        ]
    )
    units = ingress_units()
    table = events(units, means=("revenue",), covariates=("tenure",))
    mapping = definitions(
        units, means=("revenue",), covariates=("tenure",), plan={"primary": "revenue"}
    )
    views = {
        "breakout": lambda: View.breakout(()),
        "daily": View.daily,
        "asof": View.asof,
    }

    def viewed(experiment: Any, reader: Any, make: Any, name: str) -> dict[str, Any]:
        with reader:
            try:
                result = run(experiment.with_views(make()), reader, **by(name))
                table = result.readout().to_frame(backend="polars")
            except Exception as error:
                return {"$raised": raised(error)}
            return {"readout": table}

    out: dict[str, Any] = {}
    for label, make in views.items():
        for name in ("iptw", "unadjusted"):
            experiment, reader = from_frame(
                panel,
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                exposure_date="exposed",
                metrics=MEAN,
                design=observational(),
            )
            out[f"panel.{label}.{name}"] = viewed(experiment, reader, make, name)
            with warehouse(table) as con, TemporaryDirectory() as directory:
                experiment, reader = bound(con, mapping, directory)
                out[f"warehouse.{label}.{name}"] = viewed(experiment, reader, make, name)
    return out


@call(
    "directed.prior.exactly_four_errors",
    "the weak-baseline guard where the control mean read back is exactly four of its errors",
)
def _() -> Any:
    # Few units with outcomes near zero, so one float of the shift is one float of the mean.
    frame = cohort(30, 1).with_columns(((pl.col("revenue") - 20) / 100).alias("revenue"))
    options = {"run_options": {"prior": Normal(mu=0.0, sigma=0.5)}}

    def shifted(shift: float) -> dict[str, Any]:
        return analyze(
            frame.with_columns((pl.col("revenue") - shift).alias("revenue")), reading=options
        )

    probe = norm(analyze(frame)["rows"][0]["row"])["relative_confidence_set"]["reference"]
    mean, variance = (float(probe[name].removeprefix("float:")) for name in ("c", "var_c"))
    shift = mean - 4.0 * math.sqrt(variance)
    at = above = None
    # Each reading says what the guard compared when it refuses, and passes just above.
    for step in range(400):
        tried = shift + (step // 2 + 1) * (-1) ** step * math.ulp(shift)
        out = shifted(tried)
        error = out["run"]["$raised"] if "run" in out else None
        if error is None:
            above = above or {"shift": tried, "reading": out}
        elif at is None:
            context = error["context"]
            low, wide = (
                float(context[name].removeprefix("float:")) for name in ("denominator", "se")
            )
            at = {"shift": tried, "reading": out} if low == 4.0 * wide else None
        if at and above:
            break
    return {"at": at, "above": above}


@call(
    "directed.folds.training_without_an_arm",
    "clusters that leave one fold holding every control unit",
)
def _() -> Any:
    frame = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": [("control", "treat_a", "treat_b")[a] for a in (2, 0, 1, 1, 0, 0, 2, 1)],
            "geo": [f"g{g}" for g in (2, 2, 0, 1, 0, 0, 1, 2)],
            "revenue": [3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0],
            "tenure": [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, 0.6],
        }
    )
    return {
        name: analyze(frame, cluster="geo", reading={"run_options": by(name, folds=2)})
        for name in ("aipw", "dml")
    }


@call(
    "directed.folds.identities",
    "unit ids whose checksums tie, and ids beyond ASCII, in two row orders",
)
def _() -> Any:
    names = [
        "plumless",
        "buckeroo",
        "\u00e9t\u00e9",
        "e\u0301t\u00e9",
        "\u6771\u4eac",
        "\U0001f600",
        "",
        " ",
    ]
    base = cohort(60, 6)
    treated = base.with_row_index("row").filter(pl.col("variant") == "treatment")["row"].to_list()
    ids = base["user_id"].to_list()
    for row, name in zip(treated, names, strict=False):
        ids[row] = name
    frame = base.with_columns(pl.Series("user_id", ids))
    return {
        f"{label}.{name}": analyze(data, reading={"run_options": by(name, folds=3)})
        for label, data in (("given", frame), ("reversed", frame.reverse()))
        for name in ("aipw", "dml")
    }


@call(
    "directed.gate.three_arm_threshold",
    "three arms with the window at the smallest marginal propensity, and one float inside it",
)
def _() -> Any:
    frame = cohort(600, 2, arms=THREE)
    wide = analyze(frame, design=observational(min_propensity=0.4999999))
    ranges = wide["run"]["$raised"]["context"]["propensity_ranges"]
    low = min(float(entry[1].removeprefix("float:")) for entry in ranges)
    out: dict[str, Any] = {"smallest": low}
    for label, least in (("at", low), ("inside", math.nextafter(low, 1.0))):
        for overlap in ("refuse", "trim"):
            out[f"{label}.{overlap}"] = analyze(
                frame, design=observational(overlap=overlap, min_propensity=least)
            )
    return out


def apart(gap: float) -> dict[str, Any]:
    """Two arms of the same shape, ``gap`` apart on tenure, weighted equally."""
    side = np.tile([-1.0, 1.0], 30)
    frame = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(120)],
            "variant": ["control"] * 60 + ["treatment"] * 60,
            "revenue": np.concatenate([10 + side, 11 + 2 * side]),
            "tenure": np.concatenate([side, side + gap]),
        }
    )
    return analyze(frame, reading={"run_options": by("iptw", propensity_learner=Constant)})


# These gaps give 0.1 and the first difference above it, after dividing by the spread.
for _label, _gap in (("at", 0.10084389681792189), ("above", 0.10084389681792207)):
    call(
        f"directed.gate.advisory_threshold.{_label}",
        f"a standardized difference {_label} a tenth, where the balance warning starts",
    )(lambda gap=_gap: apart(gap))


@call(
    "directed.learner.huge_covariates",
    "covariates whose spread or sum is beyond the largest float, default learners",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for scale in (1e150, 1e200, 1e307):
        frame = cohort().with_columns((pl.col("tenure") * scale).alias("tenure"))
        for name in ADJUSTED:
            out[f"scale={scale!r}.{name}"] = analyze(frame, reading={"run_options": by(name)})
    return out


@call(
    "directed.covariate.object_columns",
    "a pandas object column of numbers, words, nulls, a mixture, or things that are neither",
)
def _() -> Any:
    base = cohort().to_pandas()
    tenure, tier = base["tenure"].tolist(), base["tier"].tolist()
    columns: dict[str, list[Any]] = {
        "numbers": tenure,
        "booleans": [v < 0 for v in tenure],
        "numbers_and_booleans": [v < 0 if i % 2 else v for i, v in enumerate(tenure)],
        "words": tier,
        "words_and_nulls": [None if i % 7 == 0 else v for i, v in enumerate(tier)],
        "numbers_and_nulls": [None if i % 7 == 0 else v for i, v in enumerate(tenure)],
        "words_and_numbers": [
            v if i % 2 else w for i, (v, w) in enumerate(zip(tenure, tier, strict=True))
        ],
        "lists": [[v] for v in tenure],
        "complex": [complex(v, 1.0) for v in tenure],
        "only_nulls": [None] * len(tenure),
    }
    out: dict[str, Any] = {}
    for label, values in columns.items():
        frame = base.assign(shape=pd.Series(values, dtype=object))
        for missing in ("refuse", "impute-indicator"):
            out[f"{label}.{missing}"] = analyze(
                frame, design=observational(("shape",), missing=missing)
            )
    return out


@call(
    "directed.cluster.far_apart_scales",
    "clustered unadjusted arms whose ratio, or whose joint covariance, is beyond a float",
)
def _() -> Any:
    out: dict[str, Any] = {}
    for label, frame in (("pure", rollout()), ("spanning", cohort(300, 3))):
        for low, high in ((1e-300, 1e10), (1e-160, 1e160), (1e-5, 1e5)):
            treated = pl.col("variant") == "treatment"
            scale = pl.when(treated).then(pl.lit(high)).otherwise(pl.lit(low))
            out[f"{label}.{low!r}.{high!r}"] = analyze(
                frame.with_columns((pl.col("revenue") * scale).alias("revenue")),
                cluster="geo",
                reading={"run_options": by("unadjusted")},
            )
    return out


@call("directed.order_of_refusals", "requests with two faults: which one is named")
def _() -> Any:
    nulls = with_nulls(cohort(), "tenure", 5)
    thin = cohort(300, 3).with_columns(
        (pl.col("variant") + (pl.int_range(pl.len()) % 40 == 0).cast(pl.String)).alias("geo")
    )
    few = cohort(300, 3).with_columns(pl.col("variant").alias("geo"))
    normal = {"prior": Normal(mu=0.0, sigma=0.05)}
    student = {"prior": StudentTPrior(nu=4.0, scale=0.05)}
    absent = observational(("absent",))
    strict = observational(max_smd=0.0)
    capped = [
        MetricSpec(name="revenue", type="mean", winsorization={"upper_percentile": 0.95}),
    ]
    cases: dict[str, dict[str, Any]] = {
        "missing_and_folds": {"frame": nulls, "run": by("aipw", folds=300)},
        "missing_and_overlap": {"frame": with_nulls(confounded(), "tenure", 5)},
        "missing_and_absent": {"frame": nulls, "design": observational(("tenure", "absent"))},
        "missing_and_learner": {
            "frame": nulls,
            "run": by("iptw", propensity_learner=RaisesAlways),
        },
        "ratio_and_absent": {"metrics": RATIO, "design": absent},
        "ratio_and_student": {"metrics": RATIO, "run": student},
        "student_and_scale": {"run": {**student, "value_scale": {"revenue": "log"}}},
        "student_and_absent": {"design": absent, "run": student},
        "scale_and_metric": {
            "run": {"value_scale": {"revenue": "log"}, "metrics": ["absent"]},
        },
        "estimand_and_metric": {"run": {"estimands": ["late"], "metrics": ["absent"]}},
        "estimand_and_method": {"run": {**by("psm"), "estimands": ["late"]}},
        "method_and_absent": {"design": absent, "run": by("psm")},
        "unadjusted_absolute_and_prior": {
            "cluster": "geo",
            "run": {**by("unadjusted"), **normal, "value_scale": {"revenue": "absolute"}},
        },
        "cluster_prior_and_ratio": {"cluster": "geo", "metrics": RATIO, "run": normal},
        "cluster_prior_and_scale": {
            "cluster": "geo",
            "run": {**normal, "value_scale": {"revenue": "log"}},
        },
        "cluster_prior_and_estimand": {"cluster": "geo", "run": {**normal, "estimands": ["late"]}},
        "cluster_prior_and_method": {"cluster": "geo", "run": {**normal, **by("psm")}},
        "cluster_prior_and_student": {"cluster": "geo", "run": student},
        "cluster_prior_and_estimand_of_the_design": {
            "cluster": "geo",
            "run": {**normal, "estimands": ["ate"]},
        },
        "cluster_prior_and_percentile": {"cluster": "geo", "metrics": capped, "run": normal},
        "percentile_and_two_covariates": {
            "metrics": capped,
            "run": {
                "decision_method": Method.cuped_multicovariate(covariates=["tenure", "plan_rank"])
            },
        },
        "percentile_and_estimand": {"metrics": capped, "run": {"estimands": ["late"]}},
        "scale_as_text_and_estimand": {
            "run": {"value_scale": "absolute", "estimands": ["late"]},
        },
        "scale_and_ratio": {
            "metrics": [*MEAN, *RATIO],
            "run": {"value_scale": {"revenue": "log"}},
        },
        "method_and_student": {"run": {**by("psm"), **student}},
        "one_arm_and_absent": {
            "frame": cohort().filter(pl.col("variant") == "control"),
            "design": absent,
        },
        "one_arm_and_ratio": {
            "frame": cohort().filter(pl.col("variant") == "control"),
            "metrics": RATIO,
        },
        "overlap_and_balance": {"frame": confounded(), "design": strict},
        "overlap_and_folds": {"frame": confounded(), "run": by("aipw", folds=300)},
        "overlap_and_clusters": {
            "frame": confounded().with_columns(pl.col("variant").alias("geo")),
            "cluster": "geo",
        },
        "balance_and_clusters": {"frame": few, "design": strict, "cluster": "geo"},
        "clusters_and_folds": {"frame": few, "cluster": "geo", "run": by("aipw")},
        "few_clusters_and_prior": {"frame": thin, "cluster": "geo", "run": normal},
        "prior_and_balance": {
            "frame": cohort().with_columns((pl.col("revenue") - 21.5).alias("revenue")),
            "design": strict,
            "run": normal,
        },
        "dtype_and_missing": {
            "frame": with_nulls(cohort(), "tenure", 5).with_columns(
                pl.lit(date(2025, 1, 1)).alias("day")
            ),
            "design": observational(("tenure", "day")),
        },
    }
    out: dict[str, Any] = {}
    for label, case in cases.items():
        options = {k: case[k] for k in ("metrics", "design", "cluster") if k in case}
        out[label] = analyze(
            case.get("frame", cohort()),
            reading={"run_options": case.get("run", {})},
            **options,
        )
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
