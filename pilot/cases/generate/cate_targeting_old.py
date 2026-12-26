"""Numeric snapshot of the public behaviour of CATE fitting, validation and targeting in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/cate_targeting_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python cate_targeting_old.py write <path.json>   record every call's public output
    python cate_targeting_old.py compare <path>      recompute and print every difference; exit 1 if any
    python cate_targeting_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.estimation``, ``increment.estimation.targeting``, ``increment.cate``,
``increment.results``, ``increment.workflows``, ``increment.artifacts`` and
``increment.query.artifact_contract``; the warehouse path runs on an in-memory DuckDB
database opened with one thread. Inputs are literal or seeded; nothing touches the network,
a clock or a file outside a temporary directory.

Every result depends on a split and, with clusters, on a bootstrap. The split of
``validate_cate`` and ``targeting_rule`` is a content hash of the unit or cluster id and has
no seed; ``select_targeting_rule`` takes ``seed=``; the bootstrap takes
``ClusterBootstrap(seed=...)``. The cross-fitting seed of the doubly robust score is fixed
inside the package and has no public argument.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

# Every lambda defined in a loop here is called before the loop moves on.
# ruff: noqa: B023
from __future__ import annotations

import copy
import json
import math
import pickle
import random
import statistics
import sys
import warnings
import zlib
from collections.abc import Callable, Mapping, Sequence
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
    Encouragement,
    ExclusionRestriction,
    IdentificationGate,
    MetricSpec,
    Observational,
    Randomized,
    UptakeSpec,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
)
from increment.cate import core_operations
from increment.estimation import DesignSpec, ScoreDesign, fit_cate, prune_gram, validate_cate_arrays
from increment.estimation.targeting import select_targeting_rule_arrays, targeting_rule_arrays
from increment.estimators import (
    ClusterBootstrap,
    Covariate,
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
    estimate_cate,
    select_targeting_rule,
    targeting_rule,
    validate_cate,
)
from increment.query.artifact_contract import unit_day_artifact_extension_catalog
from increment.results import (
    CateEvaluationPopulation,
    CateResult,
    CateScoreState,
    CateValidation,
    TargetingRule,
    TargetingSelection,
)
from increment.workflows import export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
STAMP = datetime(2026, 1, 1, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit rows. ``random.Random.random`` and ``NormalDist.inv_cdf`` are
# fixed algorithms, so the rows do not depend on the numpy version.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()
PLATFORMS = ("ios", "android", "web")
REGIONS = ("na", "emea", "apac")


def _gauss(rng: random.Random) -> float:
    return _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))


def cohort(
    n: int = 600,
    seed: int = 20261225,
    *,
    slope: float = 1.5,
    noise: float = 1.0,
    clusters: int = 0,
    mixed: bool = False,
    between: float = 0.0,
    confounding: float = 0.0,
    arms: Sequence[str] = (C, T),
    offset: float = 0.0,
) -> dict[str, list[Any]]:
    """One row per unit: a revenue, a conversion, a ratio denominator and covariates.

    The effect on ``revenue`` is ``1 + slope * z(spend) + 0.5 * [ios]`` (the ios term only
    when ``slope`` is not zero), so ``slope=0`` is a cohort without heterogeneity. ``clusters``
    gives that many stores of equal size, each wholly in one arm unless ``mixed``; ``between``
    is the share of the spread of ``spend`` that lies between stores. ``confounding`` assigns
    treatment with a propensity that rises with ``spend`` and is higher on ios, as an
    observational rollout would. ``offset`` is added to every revenue.
    """
    rng = random.Random(seed)
    stores = max(clusters, 1)
    store_spend = [_gauss(rng) for _ in range(stores)]
    store_shift = [0.5 * _gauss(rng) for _ in range(stores)]
    out: dict[str, list[Any]] = {
        name: []
        for name in (
            "user_id",
            "variant",
            "revenue",
            "converted",
            "orders",
            "spend",
            "tenure",
            "sessions",
            "platform",
            "region",
            "store_id",
        )
    }
    for index in range(n):
        store = index % clusters if clusters else index % 25
        z = _gauss(rng)
        if between:
            z = between * store_spend[store] + (1.0 - between) * z
        spend = 10.0 + 3.0 * z
        tenure = -3.0 * math.log(max(rng.random(), 1e-12))
        sessions = int(rng.random() * 16)
        platform = PLATFORMS[int(rng.random() * 3)]
        region = REGIONS[int(rng.random() * 3)]
        draw = rng.random()
        if confounding:
            logit = confounding * z + (0.5 if platform == "ios" else 0.0)
            arm = int(draw < 1.0 / (1.0 + math.exp(-logit)))
        elif clusters and not mixed:
            arm = store % len(arms)
        elif clusters:
            arm = (store + index // clusters) % len(arms)
        else:
            arm = index % len(arms)
        treated = float(arm > 0)
        tau = 1.0 + slope * z + (0.5 if platform == "ios" and slope else 0.0)
        revenue = (
            offset
            + 20.0
            + 0.8 * spend
            + 0.1 * min(tenure, 6.0)
            + (1.5 if platform == "web" else 0.0)
            + (store_shift[store] if clusters else 0.0)
            + tau * treated
            + noise * _gauss(rng)
        )
        rate = min(max(0.35 + 0.09 * z + treated * (0.10 + 0.15 * slope * z), 0.02), 0.98)
        out["user_id"].append(f"u{index:04d}")
        out["variant"].append(arms[arm])
        out["revenue"].append(revenue)
        out["converted"].append(int(rng.random() < rate))
        out["orders"].append(1 + int(rng.random() * 5))
        out["spend"].append(spend)
        out["tenure"].append(tenure)
        out["sessions"].append(sessions)
        out["platform"].append(platform)
        out["region"].append(region)
        out["store_id"].append(f"s{store:03d}")
    return out


def table(columns: Mapping[str, Sequence[Any]], backend: str = "polars") -> Any:
    """The columns as a dataframe of one of the three accepted libraries."""
    if backend == "polars":
        return pl.DataFrame(dict(columns))
    if backend == "pandas":
        return pd.DataFrame(dict(columns))
    return pa.table(dict(columns))


def with_columns(base: Mapping[str, Sequence[Any]], **columns: Any) -> dict[str, Any]:
    """The cohort with columns replaced or added; a callable is applied to (index, row values)."""
    out = dict(base)
    for name, value in columns.items():
        out[name] = [value(i) for i in range(len(base["user_id"]))] if callable(value) else value
    return out


REVENUE = MetricSpec(name="revenue")
CONVERTED = MetricSpec(name="converted", type="conversion")


def bind(
    columns: Any,
    *,
    backend: str = "polars",
    metrics: Any = (REVENUE,),
    control: str | None = C,
    design: Any = None,
    **options: Any,
) -> tuple[Any, Any]:
    """The summary-frame binding every dataframe call uses; a design names its own control."""
    frame = table(columns, backend) if isinstance(columns, Mapping) else columns
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control=control if design is None else None,
        metrics=list(metrics) if isinstance(metrics, tuple) else metrics,
        design=design,
        **options,
    )


def observational(*covariates: str, control: str = C, **gate: Any) -> Any:
    """An observational design over the named adjustment columns; ``gate`` sets the overlap gate."""
    missing = gate.pop("missing", "refuse")
    return Observational(
        control_group=control,
        adjustment=AdjustmentSet(covariates=covariates, missing=missing),
        gate=IdentificationGate(**gate),
    )


def arrays(columns: Mapping[str, Sequence[Any]], outcome: str = "revenue") -> dict[str, Any]:
    """The same per-unit rows as the array functions take them."""
    return {
        "y": np.asarray(columns[outcome], dtype=float),
        "d": np.asarray([float(v != C) for v in columns["variant"]]),
        "cols": {
            "spend": np.asarray(columns["spend"], dtype=float),
            "tenure": np.asarray(columns["tenure"], dtype=float),
            "sessions": np.asarray(columns["sessions"], dtype=float),
            "platform": np.asarray(columns["platform"], dtype=object),
            "region": np.asarray(columns["region"], dtype=object),
        },
        "unit_ids": np.asarray(columns["user_id"], dtype=object),
        "cluster_ids": np.asarray(columns["store_id"], dtype=object),
    }


def honest_half(identity: str) -> bool:
    """Whether the package's default split holds this unit or cluster id out (crc32 parity)."""
    return zlib.crc32(identity.encode()) % 2 == 1


# New units to score: a low, typical and extreme spend, every platform and an unseen one.
NEW = {
    "spend": np.array([2.0, 7.5, 10.0, 12.5, 18.0, 31.0]),
    "tenure": np.array([0.5, 2.0, 5.0, 6.0, 9.0, 20.0]),
    "sessions": np.array([0.0, 3.0, 8.0, 8.0, 12.0, 15.0]),
    "platform": np.array(["ios", "android", "web", "ios", "web", "kiosk"], dtype=object),
    "region": np.array(["na", "emea", "apac", "na", "emea", "apac"], dtype=object),
    "orders": np.array([1, 2, 3, 4, 5, 9]),
    "is_ios": np.array([True, False, False, True, False, False]),
    "spend_copy": np.array([2.0, 7.5, 10.0, 12.5, 18.0, 31.0]),
}
NEW_STORES = np.array(["n1", "n1", "n2", "n2", "n3", "n4"], dtype=object)
POINTS = (
    {
        "spend": 14.0,
        "tenure": 4.0,
        "sessions": 8.0,
        "platform": "ios",
        "region": "na",
        "orders": 4,
        "is_ios": True,
        "spend_copy": 14.0,
    },
    {
        "spend": 6.0,
        "tenure": 4.0,
        "sessions": 8.0,
        "platform": "android",
        "region": "emea",
        "orders": 2,
        "is_ios": False,
        "spend_copy": 6.0,
    },
)
BOOT = ClusterBootstrap(seed=7, repetitions=199)

# The cohorts most calls share. PLAIN passes the gate; NULL has no heterogeneity.
PLAIN = cohort()
NULL = cohort(slope=0.0, seed=20261226)
STORES = cohort(640, 5, clusters=80, slope=3.0, between=0.5)
STORES_NULL = cohort(600, clusters=60, slope=0.0, seed=20261226)
ROLLOUT = cohort(confounding=0.8)
STORE_ROLLOUT = cohort(720, clusters=60, slope=2.0, between=0.5, mixed=True, confounding=0.8)
# Small cohorts for the calls that record a roster of held-out units.
SMALL = cohort(120, slope=3.0)
SMALL_STORES = cohort(240, 5, clusters=40, slope=3.0, between=0.5)


# --------------------------------------------------------------------------------------
# Shared reading helpers: what a user reads from each of the four results.
# --------------------------------------------------------------------------------------


def read_fit(
    thunk: Callable[[], Any],
    *,
    points: Sequence[Mapping[str, Any]] = POINTS,
    cols: Mapping[str, Any] | None = NEW,
    cluster_ids: Any = None,
    deploy_grain: str | None = None,
) -> dict[str, Any]:
    """A fit with its live state, its effect at two points, their contrast and new-unit scores."""
    try:
        fit = thunk()
    except Exception as error:
        return {"fit": {"$raised": raised(error)}}
    out = {
        "fit": norm(fit),
        "se_reduction": attempt(lambda: fit.se_reduction),
        "score_state": attempt(lambda: fit.score_state),
    }
    for index, point in enumerate(points):
        out[f"cate_{index}"] = attempt(lambda point=point: fit.cate(point))
    if len(points) > 1:
        out["contrast"] = attempt(lambda: fit.contrast(points[0], points[-1]))
    if cols is not None:
        out["score"] = attempt(
            lambda: fit.score(cols, cluster_ids=cluster_ids, deploy_grain=deploy_grain)
        )
    return out


def reloaded(rule: Any, cols: Mapping[str, Any], cluster_ids: Any) -> dict[str, Any]:
    """The rule after a JSON round trip: whether its dump is unchanged, and its actions."""
    text = rule.model_dump_json()
    restored = TargetingRule.model_validate_json(text)
    return {
        "same_json": restored.model_dump_json() == text,
        "predict": attempt(lambda: restored.predict(cols, cluster_ids=cluster_ids)),
    }


def read_rule(
    thunk: Callable[[], Any], *, cols: Mapping[str, Any] | None = NEW, cluster_ids: Any = None
) -> dict[str, Any]:
    """A targeting rule, its actions on new units, and the same after a JSON round trip."""
    try:
        rule = thunk()
    except Exception as error:
        return {"rule": {"$raised": raised(error)}}
    out = {"rule": norm(rule)}
    if cols is not None:
        out["predict"] = attempt(lambda: rule.predict(cols, cluster_ids=cluster_ids))
        out["reloaded"] = attempt(lambda: reloaded(rule, cols, cluster_ids))
    return out


def read_selection(
    thunk: Callable[[], Any], *, cols: Mapping[str, Any] | None = NEW, cluster_ids: Any = None
) -> dict[str, Any]:
    """A selection, the properties it forwards from its rule, and the rule's actions."""
    try:
        selection = thunk()
    except Exception as error:
        return {"selection": {"$raised": raised(error)}}
    out = {
        "selection": norm(selection),
        "forwarded": attempt(
            lambda: {
                "deploy_grain": selection.deploy_grain,
                "intervention_grain": selection.intervention_grain,
                "budget_rule": selection.budget_rule,
                "achieved_fraction": selection.achieved_fraction,
            }
        ),
    }
    if cols is not None:
        out["predict"] = attempt(lambda: selection.rule.predict(cols, cluster_ids=cluster_ids))
        out["reloaded"] = attempt(lambda: reloaded(selection.rule, cols, cluster_ids))
    return out


def split_options(
    options: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """One set of keywords as estimate_cate, validate_cate and the two policy calls take them."""
    shared = ("control", "adjust", "alpha", "cluster_weight")
    held_out = ("bootstrap", "include_evaluation_population")
    unknown = set(options) - {*shared, *held_out, "ard", "n_groups", "deploy_grain"}
    assert not unknown, unknown
    fit = {k: v for k, v in options.items() if k in (*shared, "ard")}
    validation = {k: v for k, v in options.items() if k in (*shared, *held_out, "n_groups")}
    policy = {k: v for k, v in options.items() if k in (*shared, *held_out, "deploy_grain")}
    return fit, validation, policy


# An artifact's identifiers are drawn afresh at every publication and a definitions file lives
# in a temporary folder; a sample of offending rows follows the frame library's row order.
VARYING = ("artifact_id", "generation_id", "manifest_sha256", "path")


def settled(recorded: Any, keys: Sequence[str] = VARYING) -> Any:
    """A recorded result with the values that differ between two runs replaced by a marker."""
    if isinstance(recorded, dict):
        return {
            key: "<varies>" if key in keys and value is not None else settled(value, keys)
            for key, value in recorded.items()
        }
    if isinstance(recorded, list):
        return [settled(item, keys) for item in recorded]
    return recorded


def four(
    pair: Callable[[], tuple[Any, Any]],
    metric: str = "revenue",
    *,
    interact: Sequence[Any] = ("spend",),
    fraction: float = 0.4,
    fractions: Sequence[float] = (0.2, 0.4, 0.6),
    seed: int = 3,
    cluster_ids: Any = None,
    cols: Mapping[str, Any] | None = NEW,
    close: Callable[[], None] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """All four operations on one binding, each recorded on its own."""
    try:
        experiment, reader = pair()
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    fit_options, validation, policy = split_options(options)
    try:
        return {
            "estimate": read_fit(
                lambda: estimate_cate(experiment, reader, metric, interact=interact, **fit_options),
                cols=cols,
                cluster_ids=cluster_ids,
            ),
            "validate": attempt(
                lambda: validate_cate(experiment, reader, metric, interact=interact, **validation)
            ),
            "rule": read_rule(
                lambda: targeting_rule(
                    experiment, reader, metric, interact=interact, fraction=fraction, **policy
                ),
                cols=cols,
                cluster_ids=cluster_ids,
            ),
            "select": read_selection(
                lambda: select_targeting_rule(
                    experiment,
                    reader,
                    metric,
                    interact=interact,
                    fractions=fractions,
                    seed=seed,
                    **policy,
                ),
                cols=cols,
                cluster_ids=cluster_ids,
            ),
        }
    finally:
        if close is not None:
            close()


def refusals_of(
    pair: Callable[[], tuple[Any, Any]], metric: str = "revenue", **options: Any
) -> Any:
    """What each of the four operations raises (or ``accepted``) on one binding."""
    interact = options.pop("interact", ("spend",))
    fit_options, validation, policy = split_options(options)
    try:
        experiment, reader = pair()
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}

    def outcome(thunk: Callable[[], Any]) -> Any:
        try:
            thunk()
        except Exception as error:
            return {"$raised": raised(error)}
        return "accepted"

    return {
        "estimate": outcome(
            lambda: estimate_cate(experiment, reader, metric, interact=interact, **fit_options)
        ),
        "validate": outcome(
            lambda: validate_cate(experiment, reader, metric, interact=interact, **validation)
        ),
        "rule": outcome(
            lambda: targeting_rule(
                experiment, reader, metric, interact=interact, fraction=0.4, **policy
            )
        ),
        "select": outcome(
            lambda: select_targeting_rule(
                experiment,
                reader,
                metric,
                interact=interact,
                fractions=(0.2, 0.4),
                seed=3,
                **policy,
            )
        ),
    }


def stores(columns: Any = None, grain: str = "cluster", **options: Any) -> tuple[Any, Any]:
    """A cluster-randomized binding: stores are the clusters and, by default, what is treated."""
    return bind(
        STORES if columns is None else columns,
        cluster="store_id",
        intervention_grain=grain,
        **options,
    )


def rollout(*covariates: str, columns: Any = None, **options: Any) -> tuple[Any, Any]:
    """An observational binding adjusting for the named columns (spend and platform by default)."""
    gate = {
        k: options.pop(k)
        for k in ("overlap", "min_propensity", "max_smd", "missing")
        if k in options
    }
    return bind(
        ROLLOUT if columns is None else columns,
        design=observational(*(covariates or ("spend", "platform")), **gate),
        **options,
    )


# --------------------------------------------------------------------------------------
# guide.*: every example of the guide and reference pages, as written there
# --------------------------------------------------------------------------------------

HTE_PLATFORMS = ("ios", "android", "web")
HTE_REGIONS = ("na", "emea", "apac", "latam")
HTE_INTERACT = [
    "spend",
    Covariate(name="tenure", knots=4),
    Covariate(name="platform", kind="categorical"),
]
HTE_CANDIDATES = [
    Covariate(name="spend", knots=4),
    Covariate(name="tenure", knots=4),
    Covariate(name="platform", kind="categorical"),
    Covariate(name="sessions", knots=2),
    Covariate(name="referrals"),
    Covariate(name="region", kind="categorical"),
]
HTE_COLUMNS = ("spend", "tenure", "platform", "sessions", "referrals", "region")


def hte_simulate(n: int, seed: int, *, heterogeneous: bool) -> pd.DataFrame:
    """``simulate`` of ``examples/hte.py``, as written there (numpy generator and all)."""
    rng = np.random.default_rng(seed)
    spend = rng.lognormal(3.0, 0.35, n)
    tenure = rng.gamma(2.0, 3.0, n)
    platform = rng.choice(HTE_PLATFORMS, size=n, p=(0.35, 0.45, 0.20))
    sessions = rng.poisson(8.0, n).astype(float)
    referrals = rng.poisson(0.6, n).astype(float)
    region = rng.choice(HTE_REGIONS, size=n, p=(0.40, 0.30, 0.20, 0.10))
    z_spend = (spend - spend.mean()) / spend.std()
    tau = np.full(n, 0.15)
    if heterogeneous:
        tau = tau + 0.10 * z_spend + 0.08 * (platform == "ios")
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    treated = (variant == "treatment").astype(float)
    baseline = (
        1.0
        + 0.30 * z_spend
        + 0.12 * np.minimum(tenure, 6.0)
        + 0.10 * (platform == "web")
        + 0.02 * sessions
    )
    revenue = baseline + treated * tau + rng.normal(0.0, 0.40, n)
    return pd.DataFrame(
        {
            "user_id": [f"u{i:05d}" for i in range(n)],
            "variant": variant,
            "revenue": revenue,
            "spend": spend,
            "tenure": tenure,
            "platform": platform,
            "sessions": sessions,
            "referrals": referrals,
            "region": region,
            "tau_true": tau,
        }
    )


def hte_bind(frame: pd.DataFrame) -> tuple[Any, Any]:
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )


@call(
    "guide.hte.cohort_a", "examples/hte.py cohort A: fit, two points and their contrast, gate, rule"
)
def _guide_hte_a() -> Any:
    frame = hte_simulate(20_000, 20260812, heterogeneous=True)
    experiment, reader = hte_bind(frame)
    p10, p90 = (float(np.quantile(frame["spend"], q)) for q in (0.10, 0.90))
    tenure = float(frame["tenure"].median())
    high = {"spend": p90, "tenure": tenure, "platform": "ios"}
    low = {"spend": p10, "tenure": tenure, "platform": "android"}
    return {
        "estimate": read_fit(
            lambda: estimate_cate(
                experiment, reader, "revenue", control="control", interact=HTE_INTERACT, adjust=[]
            ),
            points=(high, low),
            cols=None,
        ),
        "validate": attempt(
            lambda: validate_cate(
                experiment,
                reader,
                "revenue",
                control="control",
                interact=HTE_INTERACT,
                adjust=[],
                n_groups=5,
            )
        ),
        "rule": read_rule(
            lambda: targeting_rule(
                experiment,
                reader,
                "revenue",
                control="control",
                interact=HTE_INTERACT,
                adjust=[],
                fraction=0.40,
            ),
            cols=None,
        ),
    }


@call(
    "guide.hte.cohort_b",
    "examples/hte.py cohort B (no heterogeneity): wide fit, in-sample top group, gate, rule",
)
def _guide_hte_b() -> Any:
    frame = hte_simulate(1_200, 20260813, heterogeneous=False)
    experiment, reader = hte_bind(frame)

    def top_group_in_sample(fit: Any, n_groups: int = 5) -> float:
        score = fit.score({c: frame[c].to_numpy() for c in HTE_COLUMNS}, deploy_grain="unit")
        edges = np.quantile(score, np.arange(1, n_groups) / n_groups)
        top = np.searchsorted(edges, score, side="left") == n_groups - 1
        y = frame["revenue"].to_numpy()
        treated = frame["variant"].to_numpy() == "treatment"
        return float(y[top & treated].mean() - y[top & ~treated].mean())

    def fit() -> Any:
        return estimate_cate(
            experiment, reader, "revenue", control="control", interact=HTE_CANDIDATES
        )

    return {
        "estimate": read_fit(fit, points=(), cols=None),
        "top_group_in_sample": attempt(lambda: top_group_in_sample(fit())),
        "validate": attempt(
            lambda: validate_cate(
                experiment,
                reader,
                "revenue",
                control="control",
                interact=HTE_CANDIDATES,
                n_groups=5,
            )
        ),
        "rule": read_rule(
            lambda: targeting_rule(
                experiment,
                reader,
                "revenue",
                control="control",
                interact=HTE_CANDIDATES,
                fraction=0.40,
            ),
            cols=None,
        ),
    }


@call(
    "guide.cluster_rule",
    "metric-types example: cluster rule with ClusterBootstrap(seed=7, repetitions=999), JSON reload, predict",
)
def _guide_cluster_rule() -> Any:
    experiment, reader = stores()
    new_spend, new_store_ids = NEW["spend"], NEW_STORES

    def example() -> Any:
        rule = targeting_rule(
            experiment,
            reader,
            "revenue",
            control="control",
            interact=["spend"],
            fraction=0.4,
            deploy_grain="cluster",
            cluster_weight="member_count",
            bootstrap=ClusterBootstrap(seed=7, repetitions=999),
        )
        restored = TargetingRule.model_validate_json(rule.model_dump_json())
        actions = None
        if restored.recommendation == "target":
            actions = restored.predict({"spend": new_spend}, cluster_ids=new_store_ids)
        return {"rule": rule, "restored": restored, "actions": actions}

    return attempt(example)


@call(
    "guide.cluster_scores",
    "fit.score: keyed ClusterScore records for a cluster intervention, aligned unit scores otherwise",
)
def _guide_cluster_scores() -> Any:
    out = {}
    for name, grain in (("cluster_intervention", "cluster"), ("unit_intervention", "unit")):
        experiment, reader = stores(grain=grain)
        out[name] = read_fit(
            lambda: estimate_cate(experiment, reader, "revenue", interact=["spend"]),
            cluster_ids=NEW_STORES,
        )
    return out


@call(
    "guide.outcome_covariate",
    "a column the metric's value reads refuses as interact or adjust in all four; a shared name is accepted",
)
def _guide_outcome_covariate() -> Any:
    renamed = dict(PLAIN, rev=PLAIN["revenue"])
    named = [MetricSpec(name="spend_metric", value_column="revenue"), MetricSpec(name="spend")]
    return {
        "interact_value_column": refusals_of(lambda: bind(PLAIN), interact=("revenue",)),
        "adjust_value_column": refusals_of(lambda: bind(PLAIN), adjust=("revenue",)),
        "declared_value_column": refusals_of(
            lambda: bind(renamed, metrics=[MetricSpec(name="revenue", value_column="rev")]),
            interact=("rev",),
        ),
        "column_sharing_metric_name": refusals_of(
            lambda: bind(renamed, metrics=[MetricSpec(name="revenue", value_column="rev")]),
            interact=("revenue",),
        ),
        "other_metric_outcome": refusals_of(
            lambda: bind(PLAIN, metrics=named), "spend_metric", interact=("spend",)
        ),
        "observational_adjustment_is_outcome": refusals_of(
            lambda: rollout("revenue"), interact=("spend",)
        ),
    }


@call(
    "guide.direction",
    "a decrease or neutral metric refuses the two policy calls; estimate and validate accept it",
)
def _guide_direction() -> Any:
    out = {}
    for direction in ("increase", "decrease", "neutral", None):
        metric = MetricSpec(name="revenue", preferred_direction=direction)
        out[str(direction)] = refusals_of(lambda: bind(PLAIN, metrics=[metric]))
    return out


@call(
    "guide.direction_arrays",
    "the array functions maximise y as given: the negated outcome targets a decrease",
)
def _guide_direction_arrays() -> Any:
    a = arrays(PLAIN)
    common = {"interact": [Covariate(name="spend")]}
    return {
        "as_given": read_rule(
            lambda: targeting_rule_arrays(
                a["y"], a["d"], a["cols"], a["unit_ids"], fraction=0.4, **common
            )
        ),
        "negated": read_rule(
            lambda: targeting_rule_arrays(
                -a["y"], a["d"], a["cols"], a["unit_ids"], fraction=0.4, **common
            )
        ),
        "negated_selection": read_selection(
            lambda: select_targeting_rule_arrays(
                -a["y"],
                a["d"],
                a["cols"],
                a["unit_ids"],
                fractions=(0.2, 0.4, 0.6),
                seed=3,
                **common,
            )
        ),
    }


def recording_psi(log: list[Any]) -> Callable[..., Any]:
    """A caller-supplied five-argument score that records what it is handed.

    It returns the centred inverse-propensity score of the rows it is given and keeps them all.
    """

    def psi_fn(y: Any, d: Any, X: Any, unit_ids: Any, cluster_ids: Any) -> Any:
        rows = X[:3]
        log.append(
            {
                "type": type(X).__name__,
                "shape": list(X.shape),
                "columns": getattr(X, "columns", None),
                "sources": getattr(X, "sources", None),
                "row_slice_columns": getattr(rows, "columns", None),
                "row_ellipsis_columns": getattr(X[:3, ...], "columns", None),
                "full_slice_columns": getattr(X[:3, :], "columns", None),
                "copy_columns": getattr(X.copy(), "columns", None),
                "copy_sources": getattr(X.copy(), "sources", None),
                "column_view_columns": getattr(X[:, :1], "columns", None),
                "transpose_columns": getattr(X.T, "columns", None),
                "sum_type": type(X + 1.0).__name__,
                "column_sums": np.asarray(X).sum(axis=0),
                "first_unit": str(unit_ids[0]),
                "cluster_ids": None if cluster_ids is None else int(np.unique(cluster_ids).size),
            }
        )
        pbar = float(d.mean())
        psi = (y - float(y.mean())) * (d - pbar) / (pbar * (1.0 - pbar))
        return psi, np.ones(y.shape, dtype=bool)

    return psi_fn


@call(
    "guide.psi_fn",
    "a custom five-argument psi_fn reads a ScoreDesign: columns, sources, row views, copies, cleared views",
)
def _guide_psi_fn() -> Any:
    a = arrays(ROLLOUT)
    out = {}
    for name, function, extra in (
        ("validate", validate_cate_arrays, {}),
        ("rule", targeting_rule_arrays, {"fraction": 0.4}),
        ("select", select_targeting_rule_arrays, {"fractions": (0.2, 0.4), "seed": 3}),
    ):
        log: list[Any] = []
        out[name] = {
            "result": attempt(
                lambda: function(
                    a["y"],
                    a["d"],
                    a["cols"],
                    a["unit_ids"],
                    interact=[Covariate(name="spend")],
                    adjustment=("spend", "platform", "region"),
                    psi_fn=recording_psi(log),
                    arm_summary="score",
                    **extra,
                )
            ),
            "handed": norm(log),
        }
    return out


@call(
    "guide.score_design",
    "ScoreDesign built directly: names kept by row indexing and copies, cleared by other views, plain ufunc results",
)
def _guide_score_design() -> Any:
    design = ScoreDesign(
        np.arange(12.0).reshape(4, 3),
        ("spend", "platform=web", "platform=ios"),
        ("spend", "platform", "platform"),
    )
    views = {
        "rows": design[1:3],
        "one_row": design[2],
        "mask": design[np.array([True, False, True, False])],
        "rows_full_slice": design[1:3, :],
        "rows_ellipsis": design[1:3, ...],
        "rows_reversed_columns": design[:, ::-1],
        "columns": design[:, 1:],
        "element": design[1, 2],
        "copy": design.copy(),
        "copy_f": design.copy(order="F"),
        "transpose": design.T,
        "view": design.view(),
        "ascontiguous": np.ascontiguousarray(design),
        "add": design + 1.0,
        "matmul": design @ np.ones(3),
        "reduce": np.add.reduce(design, axis=0),
        "fancy_rows": design[[0, 2]],
        "new_axis": design[None],
        "ellipsis": design[...],
        "astype": design.astype(float),
        "numpy_copy": np.copy(design),
        "deepcopy": copy.deepcopy(design),
        "pickle": pickle.loads(pickle.dumps(design)),
    }
    out = {}
    for name, value in views.items():
        out[name] = {
            "type": type(value).__name__,
            "columns": getattr(value, "columns", None),
            "sources": getattr(value, "sources", None),
            "values": np.asarray(value).tolist(),
        }
    target = np.zeros((4, 3)).view(ScoreDesign)
    np.multiply(design, 2.0, out=target)
    out["ufunc_out"] = {"type": type(target).__name__, "values": np.asarray(target).tolist()}
    return out


def unseen_columns() -> dict[str, list[Any]]:
    """ROLLOUT with a platform level carried by one unit, which the default split holds out."""
    columns = {name: list(values) for name, values in ROLLOUT.items()}
    held = next(i for i, unit in enumerate(columns["user_id"]) if honest_half(unit))
    columns["platform"][held] = "kiosk"
    return columns


@call(
    "guide.unseen_level",
    "a held-out level no training row carried: reference encoding and the unseen-level advisory, DR and custom score",
)
def _guide_unseen_level() -> Any:
    columns = unseen_columns()
    a = arrays(columns)
    log: list[Any] = []
    return {
        "doubly_robust": attempt(
            lambda: validate_cate(*rollout(columns=columns), "revenue", interact=["spend"])
        ),
        "doubly_robust_rule": read_rule(
            lambda: targeting_rule(
                *rollout(columns=columns), "revenue", interact=["spend"], fraction=0.4
            )
        ),
        "doubly_robust_select": read_selection(
            lambda: select_targeting_rule(
                *rollout(columns=columns),
                "revenue",
                interact=["spend"],
                fractions=(0.2, 0.4),
                seed=3,
            )
        ),
        "custom_score": attempt(
            lambda: validate_cate_arrays(
                a["y"],
                a["d"],
                a["cols"],
                a["unit_ids"],
                interact=[Covariate(name="spend")],
                adjustment=("spend", "platform"),
                psi_fn=recording_psi(log),
                arm_summary="score",
            )
        ),
        "custom_score_handed": norm(log),
    }


@call(
    "guide.intercept_only",
    "interact=[]: constant ranking; clustered rank evidence unavailable, gate closed, holdout interval kept",
)
def _guide_intercept_only() -> Any:
    return {
        "clustered": four(
            lambda: stores(), interact=(), bootstrap=BOOT, cluster_ids=NEW_STORES, cols={}
        ),
        "unclustered": four(lambda: bind(PLAIN), interact=(), cols=None),
    }


@call(
    "guide.deploy_grain",
    "deploy_grain None resolves from the declaration; unit for a cluster intervention refuses; cluster for a unit one",
)
def _guide_deploy_grain() -> Any:
    out = {}
    for declared in ("cluster", "unit"):
        for requested in (None, "unit", "cluster"):
            experiment, reader = stores(grain=declared)
            out[f"{declared}_intervention.deploy_{requested}"] = {
                "rule": read_rule(
                    lambda: targeting_rule(
                        experiment,
                        reader,
                        "revenue",
                        interact=["spend"],
                        fraction=0.4,
                        deploy_grain=requested,
                        bootstrap=BOOT,
                    ),
                    cluster_ids=NEW_STORES,
                ),
                "select": read_selection(
                    lambda: select_targeting_rule(
                        experiment,
                        reader,
                        "revenue",
                        interact=["spend"],
                        fractions=(0.2, 0.4),
                        seed=3,
                        deploy_grain=requested,
                        bootstrap=BOOT,
                    ),
                    cluster_ids=NEW_STORES,
                ),
            }
    out["no_cluster.deploy_cluster"] = refusals_of(lambda: bind(PLAIN), deploy_grain="cluster")
    out["no_cluster.deploy_unit"] = read_rule(
        lambda: targeting_rule(
            *bind(PLAIN), "revenue", interact=["spend"], fraction=0.4, deploy_grain="unit"
        )
    )
    return out


def uneven_stores() -> dict[str, list[Any]]:
    """STORES with every member of each third store entered twice, so stores differ in size."""
    columns: dict[str, list[Any]] = {name: [] for name in STORES}
    serial = 0
    for row in range(len(STORES["user_id"])):
        copies = 2 if int(STORES["store_id"][row][1:]) % 3 == 0 else 1
        for repeat in range(copies):
            for name in columns:
                value = STORES[name][row]
                if name == "user_id":
                    value = f"v{serial:04d}"
                    serial += 1
                elif name == "revenue":
                    value = value + 0.1 * repeat
                columns[name].append(value)
    return columns


@call(
    "guide.cluster_budget",
    "whole-cluster prefix budget: member-count and equal weights, fractions 0 and 1, an oversized leading cluster",
)
def _guide_cluster_budget() -> Any:
    columns = uneven_stores()
    out = {}
    for weight in ("member_count", "equal"):
        for fraction in (0.0, 0.01, 0.1, 0.4, 1.0):
            experiment, reader = stores(columns)
            out[f"{weight}.fraction_{fraction}"] = read_rule(
                lambda: targeting_rule(
                    experiment,
                    reader,
                    "revenue",
                    interact=["spend"],
                    fraction=fraction,
                    cluster_weight=weight,
                    bootstrap=BOOT,
                ),
                cluster_ids=NEW_STORES,
            )
    return out


@call(
    "guide.predict",
    "TargetingRule.predict and CateResult.score on new rosters: unit cutoff, cluster prefix, grains, ids, empty input",
)
def _guide_predict() -> Any:
    unit_rule = targeting_rule(*bind(PLAIN), "revenue", interact=["spend"], fraction=0.4)
    cluster_rule = targeting_rule(
        *stores(), "revenue", interact=["spend"], fraction=0.4, bootstrap=BOOT
    )
    constant = targeting_rule(*stores(), "revenue", interact=[], fraction=0.4, bootstrap=BOOT)
    fit = estimate_cate(*stores(), "revenue", interact=["spend"])
    spend = {"spend": NEW["spend"]}
    return {
        "unit_rule": attempt(lambda: unit_rule.predict(spend)),
        "unit_rule_with_ids": attempt(lambda: unit_rule.predict(spend, cluster_ids=NEW_STORES)),
        "unit_rule_as_cluster": attempt(
            lambda: unit_rule.predict(spend, cluster_ids=NEW_STORES, deploy_grain="cluster")
        ),
        "unit_rule_missing_column": attempt(lambda: unit_rule.predict({"tenure": NEW["tenure"]})),
        "unit_rule_extra_column": attempt(lambda: unit_rule.predict(NEW)),
        "unit_rule_null": attempt(lambda: unit_rule.predict({"spend": np.array([1.0, np.nan])})),
        "unit_rule_infinite": attempt(
            lambda: unit_rule.predict({"spend": np.array([1.0, np.inf])})
        ),
        "unit_rule_overflow": attempt(lambda: unit_rule.predict({"spend": np.array([1.0, 1e308])})),
        "unit_rule_empty": attempt(lambda: unit_rule.predict({"spend": np.array([])})),
        "unit_rule_two_dimensional": attempt(lambda: unit_rule.predict({"spend": np.ones((2, 2))})),
        "unit_rule_integers": attempt(lambda: unit_rule.predict({"spend": np.array([2, 12, 31])})),
        "cluster_rule": attempt(lambda: cluster_rule.predict(spend, cluster_ids=NEW_STORES)),
        "cluster_rule_integer_ids": attempt(
            lambda: cluster_rule.predict(spend, cluster_ids=np.array([1, 1, 2, 2, 3, 4]))
        ),
        "cluster_rule_without_ids": attempt(lambda: cluster_rule.predict(spend)),
        "cluster_rule_as_unit": attempt(
            lambda: cluster_rule.predict(spend, cluster_ids=NEW_STORES, deploy_grain="unit")
        ),
        "cluster_rule_ids_shape": attempt(
            lambda: cluster_rule.predict(spend, cluster_ids=NEW_STORES[:4])
        ),
        "cluster_rule_one_cluster": attempt(
            lambda: cluster_rule.predict(spend, cluster_ids=np.array(["n1"] * 6, dtype=object))
        ),
        "cluster_rule_bad_grain": attempt(
            lambda: cluster_rule.predict(spend, cluster_ids=NEW_STORES, deploy_grain="store")
        ),
        "constant_rule_roster_only": attempt(lambda: constant.predict({}, cluster_ids=NEW_STORES)),
        "constant_rule_ignored_columns": attempt(
            lambda: constant.predict(spend, cluster_ids=NEW_STORES)
        ),
        "two_covariate_rule_ragged_columns": attempt(
            lambda: targeting_rule(
                *bind(PLAIN), "revenue", interact=["spend", "tenure"], fraction=0.4
            ).predict({"spend": NEW["spend"], "tenure": NEW["tenure"][:-1]})
        ),
        "cluster_rule_all_scores_zero": attempt(
            lambda: edited(
                TargetingRule, constant.model_dump_json(), ("score_state", "intercept"), 0.0
            ).predict({}, cluster_ids=NEW_STORES)
        ),
        "score_cluster": attempt(lambda: fit.score(spend, cluster_ids=NEW_STORES)),
        "score_cluster_explicit": attempt(
            lambda: fit.score(spend, cluster_ids=NEW_STORES, deploy_grain="cluster")
        ),
        "score_as_unit": attempt(
            lambda: fit.score(spend, cluster_ids=NEW_STORES, deploy_grain="unit")
        ),
        "score_without_ids": attempt(lambda: fit.score(spend)),
        "score_ids_shape": attempt(lambda: fit.score(spend, cluster_ids=NEW_STORES[:2])),
        "score_tied_and_shuffled_ids": attempt(
            lambda: fit.score(
                {"spend": NEW["spend"][::-1]},
                cluster_ids=NEW_STORES[::-1],
            )
        ),
    }


@call(
    "guide.ratio_refused", "ratio and quantile metrics refuse in all four before unit rows are read"
)
def _guide_ratio_refused() -> Any:
    ratio = MetricSpec(name="aov", type="ratio", numerator="revenue", denominator="orders")
    quantile = MetricSpec(name="p90", type="quantile", value_column="revenue", quantile=0.9)
    return {
        "ratio": refusals_of(lambda: bind(PLAIN, metrics=[ratio]), "aov"),
        "ratio_numerator_as_covariate": refusals_of(
            lambda: bind(PLAIN, metrics=[ratio]), "aov", interact=("orders",)
        ),
        "quantile": refusals_of(lambda: bind(PLAIN, metrics=[quantile]), "p90"),
    }


@call(
    "guide.cluster_identity",
    "the declared cluster cannot be a covariate; randomized clusters must be one arm; observational may mix",
)
def _guide_cluster_identity() -> Any:
    mixed = cohort(640, 5, clusters=80, slope=3.0, between=0.5, mixed=True)
    numeric = dict(STORES, store_id=[int(s[1:]) for s in STORES["store_id"]])
    return {
        "cluster_as_interact": refusals_of(lambda: stores(numeric), interact=("store_id",)),
        "cluster_as_adjust": refusals_of(lambda: stores(numeric), adjust=("store_id",)),
        "cluster_as_adjustment": refusals_of(
            lambda: rollout("store_id", columns=numeric, cluster="store_id")
        ),
        "randomized_mixed_clusters": refusals_of(lambda: stores(mixed)),
        "randomized_mixed_clusters_unit_grain": refusals_of(lambda: stores(mixed, grain="unit")),
        "observational_mixed_clusters": refusals_of(
            lambda: rollout(columns=STORE_ROLLOUT, cluster="store_id"), bootstrap=BOOT
        ),
        "cluster_grain_without_cluster": refusals_of(
            lambda: bind(PLAIN, intervention_grain="cluster")
        ),
        "numeric_cluster_ids": four(
            lambda: stores(numeric), bootstrap=BOOT, cluster_ids=NEW_STORES
        ),
    }


# --------------------------------------------------------------------------------------
# four.*: the four operations on each variant of design, clustering and metric kind
# --------------------------------------------------------------------------------------

PLATFORM = Covariate(name="platform", kind="categorical")
REGION = Covariate(name="region", kind="categorical")

FOUR: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "mean": (
        "a mean metric with one continuous modifier; the gate passes",
        lambda: four(lambda: bind(PLAIN)),
    ),
    "null": ("a cohort without heterogeneity; the gate fails", lambda: four(lambda: bind(NULL))),
    "conversion": (
        "a conversion metric",
        lambda: four(lambda: bind(PLAIN, metrics=(CONVERTED,)), "converted"),
    ),
    "categorical": (
        "a categorical modifier only: tied scores, shared groups",
        lambda: four(lambda: bind(PLAIN), interact=(PLATFORM,)),
    ),
    "adjust": (
        "adjust= covariates as main effects beside one modifier",
        lambda: four(lambda: bind(PLAIN), adjust=("tenure", PLATFORM)),
    ),
    "wide": (
        "knots, a categorical and a plain modifier together",
        lambda: four(
            lambda: bind(PLAIN),
            interact=(Covariate(name="spend", knots=2), "tenure", PLATFORM),
            adjust=("sessions", REGION),
        ),
    ),
    "control_treatment": (
        "control= names the other arm: every effect changes sign",
        lambda: four(lambda: bind(PLAIN), control=T),
    ),
    "declared_design": (
        "a declared Randomized design supplies the control",
        lambda: four(lambda: bind(PLAIN, design=Randomized(control_group=C))),
    ),
    "stores": (
        "cluster-randomized stores, cluster intervention, member-count weights",
        lambda: four(lambda: stores(), bootstrap=BOOT, cluster_ids=NEW_STORES),
    ),
    "stores_equal": (
        "cluster-randomized stores with equal-cluster weights",
        lambda: four(
            lambda: stores(uneven_stores()),
            bootstrap=BOOT,
            cluster_weight="equal",
            cluster_ids=NEW_STORES,
        ),
    ),
    "stores_uneven_member_count": (
        "stores of unequal size with member-count weights",
        lambda: four(lambda: stores(uneven_stores()), bootstrap=BOOT, cluster_ids=NEW_STORES),
    ),
    "stores_unit_grain": (
        "dependence clusters with a unit intervention: unit policies, clustered uncertainty",
        lambda: four(lambda: stores(grain="unit"), bootstrap=BOOT),
    ),
    "stores_null": (
        "clustered cohort without heterogeneity",
        lambda: four(lambda: stores(STORES_NULL), bootstrap=BOOT, cluster_ids=NEW_STORES),
    ),
    "stores_default_bootstrap": (
        "the default ClusterBootstrap(seed=0, repetitions=999)",
        lambda: four(lambda: stores(), cluster_ids=NEW_STORES),
    ),
    "stores_conversion": (
        "a conversion metric on clustered stores",
        lambda: four(
            lambda: stores(metrics=(CONVERTED,)),
            "converted",
            bootstrap=BOOT,
            cluster_ids=NEW_STORES,
        ),
    ),
    "stores_categorical": (
        "a categorical modifier on clustered stores: tied scores under weights",
        lambda: four(
            lambda: stores(), interact=(PLATFORM,), bootstrap=BOOT, cluster_ids=NEW_STORES
        ),
    ),
    "stores_adjust": (
        "clustered stores with adjust= covariates and two modifiers",
        lambda: four(
            lambda: stores(),
            interact=("spend", "tenure"),
            adjust=(PLATFORM,),
            bootstrap=BOOT,
            cluster_ids=NEW_STORES,
        ),
    ),
    "rollout": (
        "an observational design: doubly robust scores over a numeric and a categorical adjustment",
        lambda: four(lambda: rollout()),
    ),
    "rollout_numeric": (
        "an observational design adjusting for numeric columns only",
        lambda: four(lambda: rollout("spend", "tenure")),
    ),
    "rollout_categorical": (
        "an observational design adjusting for categorical columns only",
        lambda: four(lambda: rollout("platform", "region")),
    ),
    "rollout_conversion": (
        "an observational design on a conversion metric",
        lambda: four(lambda: rollout(metrics=(CONVERTED,)), "converted"),
    ),
    "rollout_adjustment_not_modelled": (
        "the adjustment set is disjoint from interact and adjust",
        lambda: four(lambda: rollout("platform", "tenure"), adjust=("sessions",)),
    ),
    "store_rollout": (
        "an observational design with mixed-arm dependence clusters: frozen nuisances, pooled influence",
        lambda: four(lambda: rollout(columns=STORE_ROLLOUT, cluster="store_id"), bootstrap=BOOT),
    ),
    "store_rollout_equal": (
        "the clustered observational design with equal-cluster weights",
        lambda: four(
            lambda: rollout(columns=STORE_ROLLOUT, cluster="store_id"),
            bootstrap=BOOT,
            cluster_weight="equal",
        ),
    ),
    "store_rollout_cluster_grain": (
        "an observational design deployed by cluster",
        lambda: four(
            lambda: rollout(
                columns=STORE_ROLLOUT, cluster="store_id", intervention_grain="cluster"
            ),
            bootstrap=BOOT,
            cluster_ids=NEW_STORES,
        ),
    ),
}
for _name, (_about, _function) in FOUR.items():
    call(f"four.{_name}", f"all four operations: {_about}")(_function)


# --------------------------------------------------------------------------------------
# fit.*: estimate_cate's own options and what is read from a fit
# --------------------------------------------------------------------------------------


def fitted(columns: Any = None, metric: str = "revenue", **options: Any) -> dict[str, Any]:
    """estimate_cate on the plain cohort (or the given columns), read in full."""
    interact = options.pop("interact", ("spend",))
    binding = options.pop("binding", {})
    return read_fit(
        lambda: estimate_cate(
            *bind(PLAIN if columns is None else columns, **binding),
            metric,
            interact=interact,
            **options,
        )
    )


FIT: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "knots_int": (
        "knots=3: interior quantiles",
        lambda: fitted(interact=(Covariate(name="spend", knots=3),)),
    ),
    "knots_one": (
        "knots=1: the median",
        lambda: fitted(interact=(Covariate(name="spend", knots=1),)),
    ),
    "knots_tuple": (
        "explicit knot positions",
        lambda: fitted(interact=(Covariate(name="spend", knots=(8.0, 12.0)),)),
    ),
    "knots_outside_data": (
        "knots outside the data: a hinge column that never bends is pruned",
        lambda: fitted(interact=(Covariate(name="spend", knots=(-50.0, 10.0, 500.0)),)),
    ),
    "knots_many": (
        "more quantile knots than distinct values of an integer column: tied knots",
        lambda: fitted(interact=(Covariate(name="orders", knots=8),)),
    ),
    "two_categoricals": ("two categorical modifiers", lambda: fitted(interact=(PLATFORM, REGION))),
    "same_in_both": (
        "one covariate named in interact and adjust is entered once",
        lambda: fitted(interact=("spend",), adjust=("spend", "tenure")),
    ),
    "repeated": (
        "one covariate named twice in interact",
        lambda: fitted(interact=("spend", Covariate(name="spend"))),
    ),
    "adjust_only": (
        "interact=[] with adjust: an adjusted average effect",
        lambda: fitted(interact=(), adjust=("spend", PLATFORM)),
    ),
    "integer_covariate": (
        "an integer column as a continuous modifier",
        lambda: fitted(interact=("sessions",)),
    ),
    "numeric_as_categorical": (
        "a numeric column declared categorical: one level per value",
        lambda: fitted(interact=(Covariate(name="orders", kind="categorical"),)),
    ),
    "strings_as_continuous": (
        "a string column declared continuous",
        lambda: fitted(interact=("platform",)),
    ),
    "boolean_covariate": (
        "a boolean column as a continuous modifier",
        lambda: fitted(
            dict(PLAIN, is_ios=[p == "ios" for p in PLAIN["platform"]]), interact=("is_ios",)
        ),
    ),
    "collinear": (
        "a column that is an exact copy of another: pruned by name",
        lambda: fitted(
            dict(PLAIN, spend_copy=PLAIN["spend"], spend_double=[2.0 * v for v in PLAIN["spend"]]),
            interact=("spend", "spend_copy"),
            adjust=("spend_double",),
        ),
    ),
    "ard": (
        "ard=True: shrunken interaction points, no interval on cate() or contrast()",
        lambda: fitted(interact=("spend", "tenure", PLATFORM, REGION), ard=True),
    ),
    "ard_false_same_model": (
        "the same model without ARD",
        lambda: fitted(interact=("spend", "tenure", PLATFORM, REGION)),
    ),
    "ard_no_interactions": ("ard=True with interact=[]", lambda: fitted(interact=(), ard=True)),
    "ard_null": (
        "ard=True on a cohort without heterogeneity: interactions shrink towards zero",
        lambda: fitted(NULL, interact=("spend", "tenure", PLATFORM, REGION), ard=True),
    ),
    "ard_clustered": (
        "ard=True on clustered stores: the directional-average noise variance",
        lambda: read_fit(
            lambda: estimate_cate(
                *stores(), "revenue", interact=("spend", "tenure", PLATFORM), ard=True
            ),
            cluster_ids=NEW_STORES,
        ),
    ),
    "ard_clustered_equal": (
        "ard=True with equal-cluster weights",
        lambda: read_fit(
            lambda: estimate_cate(
                *stores(uneven_stores()),
                "revenue",
                interact=("spend", "tenure"),
                ard=True,
                cluster_weight="equal",
            ),
            cluster_ids=NEW_STORES,
        ),
    ),
    "clustered_wide": (
        "clustered fit with adjust and a categorical: F reference for the Wald test",
        lambda: read_fit(
            lambda: estimate_cate(
                *stores(), "revenue", interact=("spend", PLATFORM), adjust=("tenure", REGION)
            ),
            cluster_ids=NEW_STORES,
        ),
    ),
    "near_exact_fit": (
        "ard=True on an outcome the design fits to rounding error",
        lambda: fitted(
            with_columns(
                PLAIN,
                revenue=lambda i: (
                    1.0
                    + 0.5 * PLAIN["spend"][i]
                    + (2.0 + 0.25 * PLAIN["spend"][i]) * (PLAIN["variant"][i] == T)
                ),
            ),
            ard=True,
        ),
    ),
}
for _name, (_about, _function) in FIT.items():
    call(f"fit.{_name}", f"estimate_cate: {_about}")(_function)


@call(
    "fit.points",
    "cate() and contrast(): missing and extra covariates, unseen levels, pruned columns, a zero contrast",
)
def _fit_points() -> Any:
    fit = estimate_cate(*bind(PLAIN), "revenue", interact=("spend", PLATFORM))
    pruned = estimate_cate(
        *bind(dict(PLAIN, spend_copy=PLAIN["spend"])), "revenue", interact=("spend", "spend_copy")
    )
    clustered = estimate_cate(*stores(), "revenue", interact=("spend", PLATFORM))
    point = {"spend": 14.0, "platform": "ios"}
    return {
        "point": attempt(lambda: fit.cate(point)),
        "extra_ignored": attempt(lambda: fit.cate({**point, "region": "na", "nonsense": 1.0})),
        "missing_covariate": attempt(lambda: fit.cate({"spend": 14.0})),
        "empty": attempt(lambda: fit.cate({})),
        "unseen_level": attempt(lambda: fit.cate({"spend": 14.0, "platform": "kiosk"})),
        "reference_level": attempt(
            lambda: fit.cate(
                {"spend": 14.0, "platform": fit.interaction_spec.transforms[1].levels[0]}
            )
        ),
        "at_mean": attempt(
            lambda: fit.cate({"spend": fit.interaction_spec.transforms[0].mean, "platform": "web"})
        ),
        "string_number": attempt(lambda: fit.cate({"spend": "14.0", "platform": "ios"})),
        "null_value": attempt(lambda: fit.cate({"spend": None, "platform": "ios"})),
        "nan_value": attempt(lambda: fit.cate({"spend": math.nan, "platform": "ios"})),
        "contrast_same_point": attempt(lambda: fit.contrast(point, point)),
        "contrast_levels": attempt(
            lambda: fit.contrast(point, {"spend": 14.0, "platform": "android"})
        ),
        "contrast_missing": attempt(lambda: fit.contrast(point, {"platform": "ios"})),
        "pruned_needs_only_kept": attempt(lambda: pruned.cate({"spend": 14.0})),
        "pruned_names": attempt(lambda: pruned.pruned),
        "clustered_point": attempt(lambda: clustered.cate(point)),
        "clustered_same_point": attempt(lambda: clustered.contrast(point, point)),
        "clustered_contrast": attempt(
            lambda: clustered.contrast(point, {"spend": 6.0, "platform": "web"})
        ),
    }


@call("fit.dump", "a dumped CateResult is report-only: its keys, and what reloading it gives")
def _fit_dump() -> Any:
    fit = estimate_cate(*bind(PLAIN), "revenue", interact=("spend", PLATFORM))
    clustered = estimate_cate(*stores(), "revenue", interact=("spend",))

    def rebuilt(result: Any, **changes: Any) -> Any:
        fields = {name: getattr(result, name) for name in type(result).model_fields}
        return CateResult.model_validate({**fields, **changes})

    state = fit.score_state
    return {
        "dump": attempt(fit.model_dump),
        "dump_json": attempt(fit.model_dump_json),
        "reload": attempt(lambda: CateResult.model_validate_json(fit.model_dump_json())),
        "state_reload_scores": attempt(
            lambda: CateScoreState.model_validate_json(state.model_dump_json()).score(NEW)
        ),
        "state_scores": attempt(lambda: state.score(NEW)),
        "state_same_json": attempt(
            lambda: (
                CateScoreState.model_validate_json(state.model_dump_json()).model_dump_json()
                == state.model_dump_json()
            )
        ),
        "frozen": attempt(lambda: setattr(fit, "ate", 0.0)),
        "level_contradicts_alpha": attempt(lambda: rebuilt(fit, level=0.5)),
        "rebuilt_unchanged": attempt(lambda: rebuilt(fit) == fit),
        "cluster_grain_without_count": attempt(lambda: rebuilt(fit, intervention_grain="cluster")),
        "equal_weight_without_count": attempt(lambda: rebuilt(fit, cluster_weight="equal")),
        "count_above_units": attempt(lambda: rebuilt(clustered, n_clusters=10**6)),
        "one_cluster": attempt(lambda: rebuilt(clustered, n_clusters=1)),
        "dimension_changed": attempt(lambda: rebuilt(fit, dimension=3)),
        "reference_df_changed": attempt(lambda: rebuilt(fit, reference_df=7)),
        "vcov_row_removed": attempt(lambda: rebuilt(fit, vcov=fit.vcov[:-1])),
        "unsupported_direction_short": attempt(
            lambda: rebuilt(clustered, unsupported_directions=((1.0, 0.0),))
        ),
        "unsupported_direction_not_finite": attempt(
            lambda: rebuilt(clustered, unsupported_directions=((math.nan,) * clustered.dimension,))
        ),
        "clustered_without_unadjusted_vcov": attempt(
            lambda: rebuilt(clustered, unadjusted_vcov=None)
        ),
        "clustered_unadjusted_vcov_ragged": attempt(
            lambda: rebuilt(clustered, unadjusted_vcov=((1.0, 0.0),))
        ),
        "clustered_unadjusted_vcov_zero": attempt(
            lambda: rebuilt(clustered, unadjusted_vcov=((0.0, 0.0), (0.0, 0.0)))
        ),
        "clustered_vcov_asymmetric": attempt(
            lambda: rebuilt(
                clustered,
                vcov=tuple(
                    tuple(v + (1.0 if (i, j) == (0, 1) else 0.0) for j, v in enumerate(row))
                    for i, row in enumerate(clustered.vcov)
                ),
            )
        ),
        "clustered_vcov_not_finite": attempt(
            lambda: rebuilt(
                clustered, vcov=tuple(tuple(math.nan for _ in row) for row in clustered.vcov)
            )
        ),
        "clustered_vcov_negative": attempt(
            lambda: rebuilt(clustered, vcov=tuple(tuple(-v for v in row) for row in clustered.vcov))
        ),
        "unclustered_without_welch_se": attempt(lambda: rebuilt(fit, welch_se_unadjusted=None)),
        "clustered_se_unadjusted": attempt(lambda: clustered.se_unadjusted),
    }


# --------------------------------------------------------------------------------------
# options.*: every documented option at its default, a typical value, both ends and outside
# --------------------------------------------------------------------------------------


def sweep(
    name: str,
    values: Sequence[Any],
    run: Callable[[Any], Any],
) -> dict[str, Any]:
    """One sub-result per value of one option."""
    return {f"{name}={value!r}": run(value) for value in values}


TINY = math.nextafter(0.0, 1.0)
BELOW_ONE = math.nextafter(1.0, 0.0)


@call("options.alpha", "alpha on all four: typical values, both ends of (0, 1) and outside it")
def _options_alpha() -> Any:
    out = {}
    for alpha in (0.1, 0.01, 1e-12, TINY, BELOW_ONE):
        out[f"alpha={alpha!r}"] = four(lambda: bind(PLAIN), alpha=alpha, cols=None)
    for alpha in (0.0, 1.0, -0.05, 1.5, math.nan, math.inf, "0.05", None):
        out[f"alpha={alpha!r}"] = refusals_of(lambda: bind(PLAIN), alpha=alpha)
    return out


@call(
    "options.alpha_clustered",
    "alpha with clusters: the bootstrap tail a level needs against the repetitions it has",
)
def _options_alpha_clustered() -> Any:
    out = {}
    for alpha in (0.2, 0.1, 0.05, 0.01, 0.001, 1e-12, TINY, BELOW_ONE):
        out[f"alpha={alpha!r}"] = four(lambda: stores(), alpha=alpha, bootstrap=BOOT, cols=None)
    return out


@call(
    "options.n_groups",
    "validate_cate n_groups: default, typical, the minimum 2, more groups than held-out units, and below 2",
)
def _options_n_groups() -> Any:
    experiment, reader = bind(SMALL)
    return sweep(
        "n_groups",
        (5, 2, 3, 10, 100, 1, 0, -3, 2.0, 2.5, "5", None, True),
        lambda n: attempt(
            lambda: validate_cate(experiment, reader, "revenue", interact=["spend"], n_groups=n)
        ),
    )


@call(
    "options.n_groups_clustered",
    "n_groups with clusters: more groups than held-out clusters can fill",
)
def _options_n_groups_clustered() -> Any:
    experiment, reader = stores()
    return sweep(
        "n_groups",
        (2, 3, 10, 40, 1),
        lambda n: attempt(
            lambda: validate_cate(
                experiment, reader, "revenue", interact=["spend"], n_groups=n, bootstrap=BOOT
            )
        ),
    )


@call(
    "options.fraction",
    "targeting_rule fraction on a passing gate: 0, 1, typical, too small for two per arm, outside [0, 1]",
)
def _options_fraction() -> Any:
    experiment, reader = bind(PLAIN)
    return sweep(
        "fraction",
        (0.4, 0.0, 1.0, 0.5, 0.2, 0.004, 0.01, 0.02, 0.999, TINY, BELOW_ONE, 0, 1, True),
        lambda f: read_rule(
            lambda: targeting_rule(experiment, reader, "revenue", interact=["spend"], fraction=f)
        ),
    ) | sweep(
        "refused.fraction",
        (-0.01, 1.01, math.nan, math.inf, "0.4", None, (0.4,)),
        lambda f: read_rule(
            lambda: targeting_rule(experiment, reader, "revenue", interact=["spend"], fraction=f)
        ),
    )


@call(
    "options.fraction_failed_gate",
    "targeting_rule fraction on a failed gate: no policy numbers at any fraction",
)
def _options_fraction_failed() -> Any:
    experiment, reader = bind(NULL)
    return sweep(
        "fraction",
        (0.4, 0.0, 1.0, 0.004, -0.01),
        lambda f: read_rule(
            lambda: targeting_rule(experiment, reader, "revenue", interact=["spend"], fraction=f)
        ),
    )


@call(
    "options.fraction_ties",
    "targeting_rule fraction with a categorical score: the cut keeps tied units together",
)
def _options_fraction_ties() -> Any:
    experiment, reader = bind(PLAIN)
    return sweep(
        "fraction",
        (0.1, 0.3, 0.4, 0.5, 0.9),
        lambda f: read_rule(
            lambda: targeting_rule(experiment, reader, "revenue", interact=[PLATFORM], fraction=f)
        ),
    )


def selected(pair: tuple[Any, Any], **options: Any) -> dict[str, Any]:
    """select_targeting_rule with the usual grid and seed unless given."""
    options = {"fractions": (0.2, 0.4, 0.6), "seed": 3, "interact": ["spend"]} | options
    cols = options.pop("cols", None)
    cluster_ids = options.pop("cluster_ids", None)
    return read_selection(
        lambda: select_targeting_rule(*pair, "revenue", **options),
        cols=cols,
        cluster_ids=cluster_ids,
    )


@call(
    "options.fractions",
    "select_targeting_rule fractions: singleton, unsorted, with 0 and 1, a list, empty, duplicates, out of range",
)
def _options_fractions() -> Any:
    pair = bind(PLAIN)
    return sweep(
        "fractions",
        (
            (0.4,),
            (0.6, 0.2, 0.4),
            (0.0, 0.5, 1.0),
            (0.0,),
            (1.0,),
            (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
            [0.2, 0.4],
            (0, 1),
            (),
            (0.2, 0.2),
            (0.2, 1.2),
            (-0.1, 0.2),
            (0.2, math.nan),
            ("0.2", "0.4"),
            0.4,
            None,
        ),
        lambda grid: selected(pair, fractions=grid),
    )


@call(
    "options.cost_per_treated",
    "select_targeting_rule cost_per_treated: default 0, typical, larger than any effect, negative, not finite",
)
def _options_cost() -> Any:
    pair = bind(PLAIN)
    return sweep(
        "cost_per_treated",
        (0.0, 0.5, 1.5, 50.0, -1.0, 1, math.nan, math.inf, "1", None),
        lambda cost: selected(pair, cost_per_treated=cost),
    )


@call(
    "options.n_folds",
    "select_targeting_rule n_folds: default 5, the minimum 2, typical, too many for two per arm, below 2",
)
def _options_n_folds() -> Any:
    pair = bind(PLAIN)
    return sweep(
        "n_folds",
        (5, 2, 3, 10, 60, 150, 1, 0, -2, 2.0, 2.5, "5", None),
        lambda folds: selected(pair, n_folds=folds),
    )


@call(
    "options.seed",
    "select_targeting_rule seed: the outer split and folds it draws, and values it refuses",
)
def _options_seed() -> Any:
    pair = bind(SMALL)
    return sweep(
        "seed",
        (0, 1, 3, 7, 2**32, 2**63, 2**64, 2**200, -1, 1.0, 1.5, "3", None, True, np.int64(3)),
        lambda seed: selected(pair, seed=seed, include_evaluation_population=True),
    )


@call(
    "options.seed_clustered",
    "select_targeting_rule seed with clusters: whole stores move between the halves and folds",
)
def _options_seed_clustered() -> Any:
    pair = stores(SMALL_STORES)
    return sweep(
        "seed",
        (0, 1, 3, 7),
        lambda seed: selected(pair, seed=seed, bootstrap=BOOT, include_evaluation_population=True),
    )


@call(
    "options.bootstrap",
    "ClusterBootstrap on clustered validation: default, seeds, repetitions 2 (minimum) and 1, mappings, wrong types",
)
def _options_bootstrap() -> Any:
    experiment, reader = stores()

    def validated(bootstrap: Any) -> Any:
        return attempt(
            lambda: validate_cate(
                experiment, reader, "revenue", interact=["spend"], bootstrap=bootstrap()
            )
        )

    cases: dict[str, Callable[[], Any]] = {
        "None": lambda: None,
        "ClusterBootstrap()": lambda: ClusterBootstrap(),
        "seed=0,repetitions=199": lambda: ClusterBootstrap(seed=0, repetitions=199),
        "seed=7,repetitions=199": lambda: BOOT,
        "seed=8,repetitions=199": lambda: ClusterBootstrap(seed=8, repetitions=199),
        "seed=2**63,repetitions=50": lambda: ClusterBootstrap(seed=2**63, repetitions=50),
        "seed=2**200,repetitions=50": lambda: ClusterBootstrap(seed=2**200, repetitions=50),
        "repetitions=2": lambda: ClusterBootstrap(seed=7, repetitions=2),
        "repetitions=3": lambda: ClusterBootstrap(seed=7, repetitions=3),
        "repetitions=39": lambda: ClusterBootstrap(seed=7, repetitions=39),
        "repetitions=40": lambda: ClusterBootstrap(seed=7, repetitions=40),
        "repetitions=1": lambda: ClusterBootstrap(seed=7, repetitions=1),
        "repetitions=0": lambda: ClusterBootstrap(seed=7, repetitions=0),
        "seed=-1": lambda: ClusterBootstrap(seed=-1),
        "seed=True": lambda: ClusterBootstrap(seed=True),
        "seed=1.0": lambda: ClusterBootstrap(seed=1.0),
        "seed='7'": lambda: ClusterBootstrap(seed="7"),
        "repetitions=True": lambda: ClusterBootstrap(repetitions=True),
        "repetitions=10.0": lambda: ClusterBootstrap(repetitions=10.0),
        "repetitions=None": lambda: ClusterBootstrap(repetitions=None),
        "extra_field": lambda: ClusterBootstrap(seed=1, repetitions=50, draws=3),
        "numpy_integers": lambda: ClusterBootstrap(seed=np.int64(7), repetitions=np.int64(199)),
        "mapping": lambda: {"seed": 7, "repetitions": 199},
        "mapping_bad": lambda: {"seed": 7, "repetitions": 1},
        "mapping_extra": lambda: {"seed": 7, "repetitions": 50, "draws": 3},
        "tuple": lambda: (7, 199),
        "int": lambda: 199,
        "forged": lambda: ClusterBootstrap.model_construct(seed=7, repetitions=1),
        "forged_float": lambda: ClusterBootstrap.model_construct(seed=7.5, repetitions=199),
    }
    out = {name: validated(make) for name, make in cases.items()}
    out["fields"] = attempt(lambda: ClusterBootstrap())
    out["frozen"] = attempt(lambda: setattr(ClusterBootstrap(), "seed", 3))
    return out


@call(
    "options.bootstrap_policy",
    "ClusterBootstrap on the policy calls and without clusters, where it is validated but unused",
)
def _options_bootstrap_policy() -> Any:
    out = {}
    for name, make in (
        ("repetitions=2", lambda: ClusterBootstrap(seed=7, repetitions=2)),
        ("seed=8", lambda: ClusterBootstrap(seed=8, repetitions=199)),
        ("forged", lambda: ClusterBootstrap.model_construct(seed=7, repetitions=1)),
        ("mapping_bad", lambda: {"seed": -1}),
    ):
        experiment, reader = stores()
        out[f"stores.{name}"] = {
            "rule": read_rule(
                lambda: targeting_rule(
                    experiment,
                    reader,
                    "revenue",
                    interact=["spend"],
                    fraction=0.4,
                    bootstrap=make(),
                ),
                cols=None,
            ),
            "select": selected((experiment, reader), bootstrap=make()),
        }
        out[f"unclustered.{name}"] = refusals_of(lambda: bind(PLAIN), bootstrap=make())
    return out


@call(
    "options.cluster_weight",
    "cluster_weight: both values with and without clusters, and a value that is neither",
)
def _options_cluster_weight() -> Any:
    out = {}
    for weight in ("member_count", "equal", "size", None, 1):
        out[f"stores.{weight!r}"] = refusals_of(
            lambda: stores(), cluster_weight=weight, bootstrap=BOOT
        )
        out[f"unclustered.{weight!r}"] = refusals_of(lambda: bind(PLAIN), cluster_weight=weight)
    return out


@call(
    "options.control",
    "control=: default from the design, either arm, an absent arm, three arms, a non-string",
)
def _options_control() -> Any:
    three = cohort(arms=(C, T, "treatment_b"))
    numbered = dict(PLAIN, variant=[int(v == T) for v in PLAIN["variant"]])
    return {
        "default": refusals_of(lambda: bind(PLAIN)),
        "control": refusals_of(lambda: bind(PLAIN), control=C),
        "treatment": refusals_of(lambda: bind(PLAIN), control=T),
        "absent": refusals_of(lambda: bind(PLAIN), control="holdout"),
        "wrong_type": refusals_of(lambda: bind(PLAIN), control=0),
        "three_arms": refusals_of(lambda: bind(three)),
        "three_arms_named": refusals_of(lambda: bind(three), control="treatment_b"),
        "three_arms_absent": refusals_of(lambda: bind(three), control="holdout"),
        "one_arm": refusals_of(lambda: bind(dict(PLAIN, variant=[C] * len(PLAIN["variant"])))),
        "integer_arms": four(lambda: bind(numbered, control=0), cols=None),
        "integer_arms_named": refusals_of(lambda: bind(numbered, control=0), control=1),
        "no_declared_control": refusals_of(lambda: bind(PLAIN, control=None)),
        "no_declared_control_named": refusals_of(lambda: bind(PLAIN, control=None), control=C),
    }


@call(
    "options.evaluation_population",
    "include_evaluation_population: the held-out roster, weights, split, seed and frozen nuisances",
)
def _options_evaluation_population() -> Any:
    small, small_stores = SMALL, SMALL_STORES
    small_rollout = cohort(240, confounding=0.8)
    return {
        "unclustered": four(lambda: bind(small), include_evaluation_population=True, cols=None),
        "stores": four(
            lambda: stores(small_stores),
            include_evaluation_population=True,
            bootstrap=BOOT,
            cols=None,
        ),
        "stores_equal": four(
            lambda: stores(small_stores),
            include_evaluation_population=True,
            cluster_weight="equal",
            bootstrap=BOOT,
            cols=None,
        ),
        "rollout": four(
            lambda: rollout(columns=small_rollout), include_evaluation_population=True, cols=None
        ),
        "rollout_trimmed": four(
            lambda: rollout(columns=small_rollout, overlap="trim", min_propensity=0.3),
            include_evaluation_population=True,
            cols=None,
        ),
        "store_rollout": four(
            lambda: rollout(
                columns=cohort(240, clusters=40, mixed=True, confounding=0.8), cluster="store_id"
            ),
            include_evaluation_population=True,
            bootstrap=BOOT,
            cols=None,
        ),
        "false": refusals_of(lambda: bind(small), include_evaluation_population=False),
        "wrong_type": four(lambda: bind(small), include_evaluation_population="yes", cols=None),
    }


# --------------------------------------------------------------------------------------
# Warehouse inputs: the same per-unit rows as events in an in-memory DuckDB database
# --------------------------------------------------------------------------------------

ENROLLED = datetime(2026, 1, 2, 9)
CUTOFF = datetime(2026, 1, 20, tzinfo=UTC)
PROPERTIES = {"spend": "float", "tenure": "float", "sessions": "int", "platform": "string"}


def events(
    columns: Mapping[str, Sequence[Any]],
    *,
    outcome: str = "revenue",
    occurrence: bool = False,
    triggered: Callable[[int], bool] | None = None,
) -> pa.Table:
    """One profile, one enrolment and one revenue event per unit; a trigger event where asked.

    The profile precedes the enrolment, so every covariate is a ``pre_exposure`` property.
    With ``occurrence`` the revenue event exists only where the outcome is not zero, which is
    how a conversion is counted.
    """
    rows = []
    for index, user in enumerate(columns["user_id"]):
        base = {
            "user_id": user,
            "experiment_id": None,
            "group_id": None,
            "value": None,
            "store_id": columns["store_id"][index],
            **{name: columns[name][index] for name in PROPERTIES},
        }
        rows.append({**base, "ts": ENROLLED - timedelta(days=1), "event": "profile"})
        rows.append(
            {
                **base,
                "ts": ENROLLED,
                "event": "enrolled",
                "experiment_id": "exp",
                "group_id": columns["variant"][index],
            }
        )
        if triggered is not None and triggered(index):
            rows.append({**base, "ts": ENROLLED + timedelta(days=1), "event": "saw_surface"})
        if not occurrence or columns[outcome][index]:
            rows.append(
                {
                    **base,
                    "ts": ENROLLED + timedelta(days=3),
                    "event": "revenue",
                    "value": float(columns[outcome][index]),
                }
            )
    return pa.Table.from_pylist(rows)


def definitions_yaml(
    *,
    metric_type: str = "mean",
    cluster: bool = False,
    intervention_grain: str | None = None,
    trigger: bool = False,
    adjustment: Sequence[str] = (),
    end: bool = True,
    direction: str | None = None,
) -> str:
    """Definitions for the events of :func:`events`: one experiment ``exp``, one metric ``revenue``."""
    metric = "{name: revenue, type: mean, entity: user_id, fact: revenue, aggregation: sum, window_days: 7}"
    if metric_type == "conversion":
        metric = "{name: revenue, type: conversion, entity: user_id, fact: revenue, window_days: 7}"
    if direction is not None:
        metric = metric[:-1] + f", preferred_direction: {direction}}}"
    lines = [
        "dialect: duckdb",
        "fact_sources:",
        "  - name: events",
        "    sql: SELECT * FROM events",
        "    timestamp_column: ts",
        "    entities: [user_id]",
        "    properties:",
        *(
            f"      - {{name: {name}, column: {name}, dtype: {dtype}, as_of: pre_exposure}}"
            for name, dtype in PROPERTIES.items()
        ),
        "    facts:",
        "      - {name: revenue, column: value}",
        "      - {name: enrolled, column: null}",
        "      - {name: saw_surface, column: null}",
        "exposures:",
        "  - {name: assignment, fact: enrolled}",
        "  - {name: saw_surface, fact: saw_surface}",
        "metrics:",
        f"  - {metric}",
        "experiments:",
        "  - name: exp",
        "    exposure: assignment",
        "    unit: user_id",
        "    start: 2026-01-02T00:00:00",
        "    control_group: control",
        "    plan: {secondaries: [revenue]}",
    ]
    if end:
        lines.append("    end: 2026-01-09T00:00:00")
    if trigger:
        lines.append("    trigger: saw_surface")
    if cluster:
        lines.append("    cluster: store_id")
    if intervention_grain is not None:
        lines.append(f"    intervention_grain: {intervention_grain}")
    if adjustment:
        lines += ["    design:", "      mechanism: observational", "      covariates:"]
        lines += [f"        - {{property: {name}, source: events}}" for name in adjustment]
    return "\n".join(lines) + "\n"


def through_definitions(
    columns: Mapping[str, Sequence[Any]],
    read: Callable[[tuple[Any, Any]], Any],
    *,
    outcome: str = "revenue",
    triggered: Callable[[int], bool] | None = None,
    artifact: Sequence[str] | None = None,
    **declared: Any,
) -> Any:
    """``read`` the binding ``from_definitions`` gives for these rows; with ``artifact``, the
    binding of a unit-day artifact published from it with the named extension kinds
    (``("*",)`` for every catalogued one)."""
    # One thread: DuckDB then returns unit rows in one order, so sums do not move by a bit.
    con = ibis.duckdb.connect(threads=1)
    opened: list[Any] = []
    try:
        with TemporaryDirectory() as folder:
            occurrence = declared.get("metric_type") == "conversion"
            rows = events(columns, outcome=outcome, occurrence=occurrence, triggered=triggered)
            con.create_table("events", obj=rows)
            path = Path(folder) / "definitions.yml"
            path.write_text(definitions_yaml(trigger=triggered is not None, **declared))
            try:
                pair = from_definitions(
                    path,
                    con,
                    experiment_name="exp",
                    source_snapshot_evidence=SourceSnapshotEvidence(CUTOFF, {"events": CUTOFF}),
                )
            except Exception as error:
                return {"bind": {"$raised": settled(raised(error))}}
            opened.append(pair[1])
            if artifact is not None:
                context = artifact_context(*pair)
                requests = [
                    entry.request
                    for entry in unit_day_artifact_extension_catalog(context)
                    if "*" in artifact or entry.request.kind in artifact
                ]
                store = WarehouseArtifactStore(con, schema_name="artifacts")
                reference = publish_unit_day_artifact(*pair, store, extensions=requests)
                pair = from_unit_day_artifact(store, reference, expected_context=context)
                opened.append(pair[1])
            return settled(read(pair))
    finally:
        for reader in opened:
            reader.close()
        con.disconnect()


# --------------------------------------------------------------------------------------
# ingress.*: each public way the per-unit rows come in, on the same rows where it can
# --------------------------------------------------------------------------------------

SAME = cohort(240, slope=3.0)
SAME_STORES = cohort(240, 5, clusters=40, slope=3.0, between=0.5)
SAME_ROLLOUT = cohort(240, confounding=0.8)


def as_panel(columns: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """Two days per unit: the whole outcome on the first, zero on the second."""
    out: dict[str, list[Any]] = {name: [] for name in columns}
    out["ds"] = []
    for index in range(len(columns["user_id"])):
        for day in range(2):
            for name in columns:
                value = columns[name][index]
                if name in ("revenue", "converted", "orders") and day:
                    value = type(value)(0)
                out[name].append(value)
            out["ds"].append(date(2026, 1, 2 + day))
    return out


def bind_panel(columns: Mapping[str, Sequence[Any]], **options: Any) -> tuple[Any, Any]:
    design = options.pop("design", None)
    return from_frame(
        table(as_panel(columns)),
        shape="panel",
        unit="user_id",
        group="variant",
        date="ds",
        control=C if design is None else None,
        metrics=[REVENUE],
        design=design,
        **options,
    )


def both_models(pair: Callable[[], tuple[Any, Any]], **options: Any) -> dict[str, Any]:
    """The four operations without covariates and with one numeric and one categorical."""
    return {
        "intercept_only": four(pair, interact=(), cols=None, **options),
        "covariates": four(pair, interact=("spend", PLATFORM), cols=None, **options),
    }


def read_both(**options: Any) -> Callable[[tuple[Any, Any]], Any]:
    return lambda pair: both_models(lambda: pair, **options)


def read_four(**options: Any) -> Callable[[tuple[Any, Any]], Any]:
    return lambda pair: four(lambda: pair, cols=None, **options)


INGRESS: dict[str, tuple[str, Callable[[], Any]]] = {
    "same.summary": (
        "one randomized cohort through from_frame(shape='summary')",
        lambda: both_models(lambda: bind(SAME)),
    ),
    "same.panel": (
        "the same cohort through from_frame(shape='panel')",
        lambda: both_models(lambda: bind_panel(SAME)),
    ),
    "same.definitions": (
        "the same cohort through from_definitions on DuckDB",
        lambda: through_definitions(SAME, read_both()),
    ),
    "same.artifact": (
        "the same cohort through a published unit-day artifact: covariates are not carried for a randomized design",
        lambda: through_definitions(SAME, read_both(), artifact=("*",)),
    ),
    "observational.summary": (
        "one observational cohort through from_frame(shape='summary')",
        lambda: four(lambda: rollout(columns=SAME_ROLLOUT), cols=None),
    ),
    "observational.panel": (
        "the same observational cohort through from_frame(shape='panel')",
        lambda: four(
            lambda: bind_panel(SAME_ROLLOUT, design=observational("spend", "platform")), cols=None
        ),
    ),
    "observational.definitions": (
        "the same observational cohort through from_definitions",
        lambda: through_definitions(SAME_ROLLOUT, read_four(), adjustment=("spend", "platform")),
    ),
    "observational.artifact": (
        "the same observational cohort through an artifact that publishes its declared covariates",
        lambda: through_definitions(
            SAME_ROLLOUT, read_four(), adjustment=("spend", "platform"), artifact=("*",)
        ),
    ),
    "observational.artifact_undeclared_covariate": (
        "an artifact serves declared covariates only: an interact column outside the adjustment set",
        lambda: through_definitions(
            SAME_ROLLOUT,
            lambda pair: four(lambda: pair, interact=("tenure",), cols=None),
            adjustment=("spend", "platform"),
            artifact=("*",),
        ),
    ),
    "observational.artifact_without_covariates": (
        "an observational artifact published with no requested extension still carries its declared covariates",
        lambda: through_definitions(
            SAME_ROLLOUT, read_four(), adjustment=("spend", "platform"), artifact=()
        ),
    ),
    "stores.summary": (
        "one cluster-randomized cohort through from_frame(shape='summary')",
        lambda: both_models(lambda: stores(SAME_STORES), bootstrap=BOOT),
    ),
    "stores.panel": (
        "a unit panel cannot carry cluster identity",
        lambda: both_models(lambda: bind_panel(SAME_STORES, cluster="store_id"), bootstrap=BOOT),
    ),
    "stores.panel_intervention_grain": (
        "the panel shape takes no intervention_grain",
        lambda: both_models(
            lambda: bind_panel(SAME_STORES, cluster="store_id", intervention_grain="cluster")
        ),
    ),
    "stores.definitions": (
        "the same clustered cohort through from_definitions (cluster and intervention_grain declared)",
        lambda: through_definitions(
            SAME_STORES, read_both(bootstrap=BOOT), cluster=True, intervention_grain="cluster"
        ),
    ),
    "stores.definitions_unit_grain": (
        "from_definitions with a cluster and the default unit intervention",
        lambda: through_definitions(
            SAME_STORES, read_four(interact=("spend", PLATFORM), bootstrap=BOOT), cluster=True
        ),
    ),
    "stores.artifact": (
        "the same clustered cohort through an artifact with its cluster-identity extension",
        lambda: through_definitions(
            SAME_STORES,
            read_both(bootstrap=BOOT),
            cluster=True,
            intervention_grain="cluster",
            artifact=("*",),
        ),
    ),
    "stores.artifact_without_identity": (
        "a clustered artifact published without the cluster-identity extension",
        lambda: through_definitions(
            SAME_STORES,
            read_both(bootstrap=BOOT),
            cluster=True,
            intervention_grain="cluster",
            artifact=(),
        ),
    ),
    "stores.definitions_mixed_arms": (
        "from_definitions refuses a randomized cluster that spans both arms",
        lambda: through_definitions(
            cohort(240, 5, clusters=40, slope=3.0, between=0.5, mixed=True),
            lambda pair: refusals_of(lambda: pair, bootstrap=BOOT),
            cluster=True,
        ),
    ),
    "trigger.definitions": (
        "a declared trigger: from_definitions fits the triggered units only",
        lambda: through_definitions(SAME, read_both(), triggered=lambda i: i % 3 != 0),
    ),
    "trigger.artifact": (
        "a declared trigger through an artifact with explicit trigger extensions",
        lambda: through_definitions(
            SAME,
            read_both(),
            triggered=lambda i: i % 3 != 0,
            artifact=("trigger_population", "trigger_measure_stats"),
        ),
    ),
    "trigger.artifact_without_extension": (
        "a declared trigger through an artifact without the trigger extensions",
        lambda: through_definitions(
            SAME,
            lambda pair: refusals_of(lambda: pair, interact=()),
            triggered=lambda i: i % 3 != 0,
            artifact=(),
        ),
    ),
    "trigger.observational_definitions": (
        "a trigger and an observational design through from_definitions",
        lambda: through_definitions(
            SAME_ROLLOUT,
            read_four(),
            triggered=lambda i: i % 3 != 0,
            adjustment=("spend", "platform"),
        ),
    ),
    "trigger.observational_artifact": (
        "a trigger and an observational design through an artifact with every extension",
        lambda: through_definitions(
            SAME_ROLLOUT,
            read_four(),
            triggered=lambda i: i % 3 != 0,
            adjustment=("spend", "platform"),
            artifact=("*",),
        ),
    ),
    "trigger.nobody": (
        "a declared trigger that no unit meets",
        lambda: through_definitions(
            SAME, lambda pair: refusals_of(lambda: pair), triggered=lambda i: False
        ),
    ),
    "definitions.conversion": (
        "a conversion metric through from_definitions and through the summary frame",
        lambda: {
            "definitions": through_definitions(
                SAME,
                read_four(interact=("spend", PLATFORM)),
                outcome="converted",
                metric_type="conversion",
            ),
            "summary": four(
                lambda: bind(
                    SAME,
                    metrics=[
                        MetricSpec(name="revenue", type="conversion", value_column="converted")
                    ],
                ),
                interact=("spend", PLATFORM),
                cols=None,
            ),
        },
    ),
    "definitions.cluster_grain_without_cluster": (
        "definitions that declare intervention_grain: cluster without a cluster",
        lambda: through_definitions(
            SAME, lambda pair: refusals_of(lambda: pair), intervention_grain="cluster"
        ),
    ),
    "definitions.direction": (
        "preferred_direction declared in definitions refuses the policy calls",
        lambda: through_definitions(
            SAME, lambda pair: refusals_of(lambda: pair), direction="decrease"
        ),
    ),
    "definitions.properties": (
        "covariates resolved as properties: an integer one, an undeclared column, the cluster column",
        lambda: through_definitions(
            SAME_STORES,
            lambda pair: {
                "integer": read_fit(
                    lambda: estimate_cate(*pair, "revenue", interact=["sessions"]), cols=None
                ),
                "undeclared": refusals_of(lambda: pair, interact=("region",)),
                "cluster_column": refusals_of(lambda: pair, interact=("store_id",), bootstrap=BOOT),
            },
            cluster=True,
        ),
    ),
    "definitions.repeat_without_end": (
        "three calls on one from_definitions binding of an experiment that declares no end",
        lambda: through_definitions(
            SAME,
            lambda pair: {
                f"call_{index}": read_fit(
                    lambda: estimate_cate(*pair, "revenue", interact=["spend"]),
                    cols=None,
                    points=(),
                )
                for index in range(3)
            },
            end=False,
        ),
    ),
    "definitions.repeat_with_end": (
        "three calls on one from_definitions binding of an experiment that declares its end",
        lambda: through_definitions(
            SAME,
            lambda pair: {
                f"call_{index}": read_fit(
                    lambda: estimate_cate(*pair, "revenue", interact=["spend"]),
                    cols=None,
                    points=(),
                )
                for index in range(3)
            },
        ),
    ),
}
for _name, (_about, _function) in INGRESS.items():
    call(f"ingress.{_name}", _about)(_function)


@call("ingress.moments", "portable moments carry no unit rows: what each of the four raises")
def _ingress_moments() -> Any:
    def exported() -> tuple[Any, Any]:
        experiment, reader = bind(SAME)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "moments.parquet"
            export_moments(experiment, reader, path)
            rows = pq.read_table(path).to_pylist()
        return from_moments(rows, metrics=[REVENUE], control=C)

    return {
        "with_covariate": refusals_of(exported),
        "without_covariates": refusals_of(exported, interact=()),
    }


@call(
    "ingress.switchback",
    "a switchback panel is not a unit-grain source: what each of the four raises",
)
def _ingress_switchback() -> Any:
    def switchback() -> tuple[Any, Any]:
        cells = {
            ("a", 0): ("CT", (10, 13)),
            ("a", 1): ("TC", (14, 11)),
            ("b", 0): ("CT", (8, 9)),
            ("b", 1): ("CT", (12, 12)),
        }
        rows = [
            {
                "unit": unit,
                "cycle": cycle,
                "period": period,
                "step": 0,
                "group": T if arm == "T" else C,
                "revenue": float(value),
                "spend": float(period),
            }
            for (unit, cycle), (arms, values) in cells.items()
            for period, (arm, value) in enumerate(zip(arms, values, strict=True))
        ]
        return from_switchback_frame(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[REVENUE],
            identification=Randomized(control_group=C, allocation={C: 0.5, T: 0.5}),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(
                    washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
                ),
            ),
        )

    return {
        "with_covariate": refusals_of(switchback),
        "without_covariates": refusals_of(switchback, interact=()),
    }


# --------------------------------------------------------------------------------------
# observational.*: the combination with an observational design (its own options are its unit's)
# --------------------------------------------------------------------------------------

STRONG_ROLLOUT = cohort(240, confounding=4.0)


@call(
    "observational.overlap",
    "the overlap gate on doubly robust scores: refuse, trim, min_propensity from its default to near one half",
)
def _observational_overlap() -> Any:
    out = {}
    gates: dict[str, dict[str, Any]] = {
        "default": {},
        "trim": {"overlap": "trim"},
        "trim_0.1": {"overlap": "trim", "min_propensity": 0.1},
        "trim_0.3": {"overlap": "trim", "min_propensity": 0.3},
        "trim_0.45": {"overlap": "trim", "min_propensity": 0.45},
        "refuse_0.1": {"overlap": "refuse", "min_propensity": 0.1},
        "refuse_tiny": {"overlap": "refuse", "min_propensity": 1e-9},
        "min_propensity_0": {"min_propensity": 0.0},
        "min_propensity_half": {"overlap": "trim", "min_propensity": 0.5},
        "min_propensity_negative": {"min_propensity": -0.1},
    }
    for cohort_name, columns in (("mild", SAME_ROLLOUT), ("strong", STRONG_ROLLOUT)):
        for name, gate in gates.items():
            out[f"{cohort_name}.{name}"] = four(
                lambda: rollout(columns=columns, **gate),
                cols=None,
            )
    return out


@call(
    "observational.unsupported",
    "observational policies this path refuses before reading: missing-value policies, max_smd; other mechanisms",
)
def _observational_unsupported() -> Any:
    out = {}
    for missing in ("refuse", "impute-indicator", "pattern", "complete-case", "allow"):
        out[f"missing={missing}"] = refusals_of(lambda: rollout(missing=missing))
    for max_smd in (None, 0.1, 10.0):
        out[f"max_smd={max_smd}"] = refusals_of(lambda: rollout(max_smd=max_smd))
    out["encouragement"] = refusals_of(
        lambda: bind(
            dict(
                PLAIN, clicked=[int(v == T and i % 3 == 0) for i, v in enumerate(PLAIN["variant"])]
            ),
            design=Encouragement(
                control_group=C,
                uptake=UptakeSpec(fact="clicked"),
                one_sided=True,
                exclusion_restriction=ExclusionRestriction(justification="reference"),
            ),
            uptake="clicked",
        )
    )
    out["empty_adjustment"] = refusals_of(lambda: bind(ROLLOUT, design=observational()))
    return out


@call(
    "observational.adjustment_columns",
    "adjustment column kinds: integer, boolean, string, dates, decimals, nulls, and one also interacted",
)
def _observational_adjustment_columns() -> Any:
    n = len(SAME_ROLLOUT["user_id"])
    extra = dict(
        SAME_ROLLOUT,
        is_ios=[p == "ios" for p in SAME_ROLLOUT["platform"]],
        joined=[date(2025, 1, 1) + timedelta(days=i % 90) for i in range(n)],
        spend_decimal=[Decimal(f"{v:.2f}") for v in SAME_ROLLOUT["spend"]],
        spend_null=[None if i == 5 else v for i, v in enumerate(SAME_ROLLOUT["spend"])],
        spend_nan=[math.nan if i == 5 else v for i, v in enumerate(SAME_ROLLOUT["spend"])],
        platform_null=[None if i == 5 else v for i, v in enumerate(SAME_ROLLOUT["platform"])],
        constant=[1.0] * n,
        one_level=["all"] * n,
    )
    cases = {
        "integer": ("sessions",),
        "boolean": ("is_ios",),
        "string_and_number": ("platform", "spend"),
        "date": ("joined",),
        "decimal": ("spend_decimal",),
        "null_number": ("spend_null",),
        "nan_number": ("spend_nan",),
        "null_string": ("platform_null",),
        "constant_number": ("constant", "spend"),
        "one_level_string": ("one_level", "spend"),
        "absent_column": ("nope",),
        "repeated": ("spend", "spend"),
    }
    out = {
        name: refusals_of(lambda: rollout(*covariates, columns=extra))
        for name, covariates in cases.items()
    }
    out["also_interacted_as_categorical"] = four(
        lambda: rollout("platform", "spend", columns=extra), interact=(PLATFORM, "spend"), cols=None
    )
    out["null_in_interact_only"] = refusals_of(
        lambda: rollout("platform", columns=extra), interact=("spend_null",)
    )
    return out


@call(
    "observational.clusters",
    "clustered doubly robust scores: trimming with unit and cluster deployment, weights, an arm emptied by the gate",
)
def _observational_clusters() -> Any:
    strong = cohort(240, clusters=40, mixed=True, confounding=4.0)
    mild = cohort(240, clusters=40, mixed=True, confounding=0.8)
    out = {}
    for name, columns, gate, grain in (
        ("mild.trim_0.3.unit", mild, {"overlap": "trim", "min_propensity": 0.3}, "unit"),
        ("mild.trim_0.3.cluster", mild, {"overlap": "trim", "min_propensity": 0.3}, "cluster"),
        ("mild.default.cluster", mild, {}, "cluster"),
        ("strong.default.unit", strong, {}, "unit"),
        ("strong.trim.unit", strong, {"overlap": "trim"}, "unit"),
        ("strong.trim_0.45.unit", strong, {"overlap": "trim", "min_propensity": 0.45}, "unit"),
    ):
        out[name] = four(
            lambda: rollout(
                columns=columns,
                cluster="store_id",
                intervention_grain=grain,
                **gate,
            ),
            bootstrap=BOOT,
            cols=None,
        )
    return out


# --------------------------------------------------------------------------------------
# thin.*: every way a clustered result comes back with a number missing
# --------------------------------------------------------------------------------------


@call(
    "thin.few_clusters",
    "few stores: groups and arms without two clusters, empty groups, replicates that lose an arm",
)
def _thin_few_clusters() -> Any:
    out = {}
    for k in (4, 6, 8, 12, 20):
        columns = cohort(12 * k, 5, clusters=k, slope=3.0, between=0.5)
        for weight in ("member_count", "equal"):
            out[f"stores={k}.{weight}"] = four(
                lambda: stores(columns),
                bootstrap=BOOT,
                cluster_weight=weight,
                cols=None,
            )
    return out


@call(
    "thin.few_clusters_observational",
    "few mixed-arm stores under an observational design: pooled influence with one or two clusters",
)
def _thin_few_clusters_observational() -> Any:
    out = {}
    for k in (2, 3, 4, 6, 10):
        columns = cohort(40 * k if k < 4 else 20 * k, clusters=k, mixed=True, confounding=0.8)
        for grain in ("unit", "cluster"):
            out[f"stores={k}.{grain}"] = four(
                lambda: rollout(columns=columns, cluster="store_id", intervention_grain=grain),
                bootstrap=BOOT,
                cols=None,
            )
    return out


@call(
    "thin.constant_outcome",
    "held-out outcomes without variation: a constant group, a constant arm, an all-zero conversion",
)
def _thin_constant_outcome() -> Any:
    held = [honest_half(store) for store in STORES["store_id"]]
    flat_holdout = dict(
        STORES, revenue=[3.0 if h else v for h, v in zip(held, STORES["revenue"], strict=True)]
    )
    flat_arm = dict(
        STORES,
        revenue=[
            3.0 if h and variant == C else v
            for h, v, variant in zip(held, STORES["revenue"], STORES["variant"], strict=True)
        ],
    )
    rare = dict(STORES, converted=[int(i % 97 == 0) for i in range(len(held))])
    plain_held = [honest_half(unit) for unit in PLAIN["user_id"]]
    flat_plain = dict(
        PLAIN, revenue=[3.0 if h else v for h, v in zip(plain_held, PLAIN["revenue"], strict=True)]
    )
    return {
        "clustered_flat_holdout": four(lambda: stores(flat_holdout), bootstrap=BOOT, cols=None),
        "clustered_flat_control_arm": four(lambda: stores(flat_arm), bootstrap=BOOT, cols=None),
        "clustered_rare_conversion": four(
            lambda: stores(rare, metrics=(CONVERTED,)), "converted", bootstrap=BOOT, cols=None
        ),
        "unclustered_flat_holdout": four(lambda: bind(flat_plain), cols=None),
    }


@call(
    "thin.single_arm_stores",
    "a held-out half whose treated (or control) stores number one, and a targeted set of one arm",
)
def _thin_single_arm_stores() -> Any:
    names = [f"s{index:03d}" for index in range(400)]
    held = [name for name in names if honest_half(name)]
    fitted = [name for name in names if not honest_half(name)]

    def build(held_control: int, held_treated: int, members: int = 8) -> dict[str, list[Any]]:
        chosen = (
            [(name, C) for name in fitted[:10]]
            + [(name, T) for name in fitted[10:20]]
            + [(name, C) for name in held[:held_control]]
            + [(name, T) for name in held[held_control : held_control + held_treated]]
        )
        base = cohort(len(chosen) * members, 9, slope=3.0)
        columns = {name: list(values) for name, values in base.items()}
        for row in range(len(columns["user_id"])):
            store, arm = chosen[row // members]
            columns["store_id"][row] = store
            columns["variant"][row] = arm
            columns["revenue"][row] = base["revenue"][row] + (2.0 if arm == T else 0.0)
        return columns

    out = {}
    for held_control, held_treated in ((6, 1), (1, 6), (1, 1), (2, 2), (6, 6)):
        columns = build(held_control, held_treated)
        out[f"held_control={held_control}.held_treated={held_treated}"] = four(
            lambda: stores(columns),
            bootstrap=BOOT,
            cols=None,
        )
    return out


# --------------------------------------------------------------------------------------
# refuse.*: refusals by kind (options are under options.*, ingress under ingress.*)
# --------------------------------------------------------------------------------------


@call(
    "refuse.declarations",
    "declarations: an undeclared metric, metric kinds CATE does not fit, a retention metric",
)
def _refuse_declarations() -> Any:
    quantile = MetricSpec(name="p90", type="quantile", value_column="revenue", quantile=0.9)
    two = [REVENUE, CONVERTED]
    return {
        "undeclared_metric": refusals_of(lambda: bind(PLAIN), "orders"),
        "undeclared_metric_two_declared": refusals_of(lambda: bind(PLAIN, metrics=two), "aov"),
        "second_declared_metric": refusals_of(lambda: bind(PLAIN, metrics=two), "converted"),
        "metric_none": refusals_of(lambda: bind(PLAIN), None),
        "quantile_before_covariates": refusals_of(
            lambda: bind(PLAIN, metrics=[quantile]), "p90", interact=("nope",)
        ),
        "retention": refusals_of(
            lambda: bind(
                PLAIN,
                metrics=[
                    MetricSpec(
                        name="kept", type="retention", value_column="converted", threshold_days=7
                    )
                ],
            ),
            "kept",
        ),
        "mean_with_winsorization": refusals_of(
            lambda: bind(PLAIN, metrics=[MetricSpec(name="revenue", missing="zero")])
        ),
    }


@call(
    "refuse.columns",
    "columns: a covariate the frame lacks, one declared two ways, duplicate units, a missing cluster column",
)
def _refuse_columns() -> Any:
    doubled = with_columns(PLAIN, user_id=lambda i: f"u{i // 2:04d}")
    return {
        "absent_interact": refusals_of(lambda: bind(PLAIN), interact=("nope",)),
        "absent_adjust": refusals_of(lambda: bind(PLAIN), adjust=("nope",)),
        "both_kinds": refusals_of(lambda: bind(PLAIN), interact=("platform",), adjust=(PLATFORM,)),
        "both_kinds_in_interact": refusals_of(
            lambda: bind(PLAIN),
            interact=(Covariate(name="orders"), Covariate(name="orders", kind="categorical")),
        ),
        "two_knot_sets": refusals_of(
            lambda: bind(PLAIN),
            interact=(Covariate(name="spend", knots=2),),
            adjust=(Covariate(name="spend", knots=3),),
        ),
        "knots_and_none": refusals_of(
            lambda: bind(PLAIN), interact=(Covariate(name="spend", knots=2),), adjust=("spend",)
        ),
        "duplicate_units": settled(refusals_of(lambda: bind(doubled)), ("units",)),
        "absent_cluster_column": refusals_of(lambda: bind(PLAIN, cluster="nope")),
        "unit_column_as_covariate": refusals_of(lambda: bind(PLAIN), interact=("user_id",)),
        "group_column_as_covariate": refusals_of(lambda: bind(PLAIN), interact=("variant",)),
        "served_name_as_covariate": refusals_of(
            lambda: bind(with_columns(PLAIN, y=PLAIN["spend"], unit_id=PLAIN["spend"])),
            interact=("y", "unit_id"),
        ),
        "group_id_named_covariate": four(
            lambda: bind(with_columns(PLAIN, group_id=PLAIN["spend"], cluster_id=PLAIN["tenure"])),
            interact=("group_id", "cluster_id"),
            cols=None,
        ),
    }


@call(
    "refuse.values",
    "values: nulls, NaN and infinities in outcome and covariates; constant columns; too few units",
)
def _refuse_values() -> Any:
    n = len(PLAIN["user_id"])

    def at(column: str, value: Any, index: int = 7) -> dict[str, Any]:
        return with_columns(PLAIN, **{column: lambda i: value if i == index else PLAIN[column][i]})

    tiny = {name: values[:6] for name, values in PLAIN.items()}
    one_treated = with_columns(
        {name: values[:40] for name, values in PLAIN.items()},
        variant=lambda i: T if i == 0 else C,
    )
    return {
        "null_spend": refusals_of(lambda: bind(at("spend", None))),
        "nan_spend": refusals_of(lambda: bind(at("spend", math.nan))),
        "infinite_spend": refusals_of(lambda: bind(at("spend", math.inf))),
        "null_platform": refusals_of(lambda: bind(at("platform", None)), interact=(PLATFORM,)),
        "empty_string_platform": refusals_of(
            lambda: bind(at("platform", "")), interact=(PLATFORM,)
        ),
        "null_adjust": refusals_of(lambda: bind(at("tenure", None)), adjust=("tenure",)),
        "null_unused_column": refusals_of(lambda: bind(at("tenure", None))),
        "null_revenue": refusals_of(lambda: bind(at("revenue", None))),
        "nan_revenue": refusals_of(lambda: bind(at("revenue", math.nan))),
        "infinite_revenue": refusals_of(lambda: bind(at("revenue", math.inf))),
        "null_revenue_zero_policy": refusals_of(
            lambda: bind(at("revenue", None), metrics=[MetricSpec(name="revenue", missing="zero")])
        ),
        "null_variant": refusals_of(lambda: bind(at("variant", None))),
        "null_variant_excluded": refusals_of(
            lambda: bind(at("variant", None), on_unassigned="exclude")
        ),
        "null_unit": refusals_of(lambda: bind(at("user_id", None))),
        "constant_covariate": refusals_of(lambda: bind(with_columns(PLAIN, spend=[3.0] * n))),
        "constant_adjust": refusals_of(
            lambda: bind(with_columns(PLAIN, tenure=[3.0] * n)), adjust=("tenure",)
        ),
        "single_level": refusals_of(
            lambda: bind(with_columns(PLAIN, platform=["web"] * n)), interact=(PLATFORM,)
        ),
        "constant_revenue": refusals_of(lambda: bind(with_columns(PLAIN, revenue=[5.0] * n))),
        "constant_revenue_within_arms": refusals_of(
            lambda: bind(with_columns(PLAIN, revenue=lambda i: 5.0 + (PLAIN["variant"][i] == T)))
        ),
        "constant_revenue_one_arm": refusals_of(
            lambda: bind(
                with_columns(
                    PLAIN,
                    revenue=lambda i: 5.0 if PLAIN["variant"][i] == C else PLAIN["revenue"][i],
                )
            )
        ),
        "six_units": refusals_of(lambda: bind(tiny)),
        "six_units_no_covariates": refusals_of(lambda: bind(tiny), interact=()),
        "one_treated_unit": refusals_of(lambda: bind(one_treated)),
        "one_treated_unit_no_covariates": refusals_of(lambda: bind(one_treated), interact=()),
        "empty_frame": refusals_of(lambda: bind({name: [] for name in PLAIN})),
    }


@call(
    "refuse.design_shape",
    "designs the fit cannot support: too wide for its units, thin one-hot cells, a row fitted exactly, collinear columns",
)
def _refuse_design_shape() -> Any:
    small = {name: values[:48] for name, values in PLAIN.items()}
    rare_adjust = with_columns(
        PLAIN, platform=lambda i: "kiosk" if i == 11 else PLAIN["platform"][i]
    )
    rare_interact = with_columns(
        PLAIN, platform=lambda i: "kiosk" if i in (10, 11, 13) else PLAIN["platform"][i]
    )
    spike = with_columns(PLAIN, spike=lambda i: float(i == 11))
    spike_pair = with_columns(PLAIN, spike=lambda i: float(i in (10, 11)))
    return {
        "width_at_bound": refusals_of(
            lambda: bind({name: values[:40] for name, values in PLAIN.items()}),
            interact=("spend", "tenure"),
        ),
        "width_over_bound": refusals_of(
            lambda: bind({name: values[:38] for name, values in PLAIN.items()}),
            interact=("spend", "tenure"),
        ),
        "too_wide": refusals_of(
            lambda: bind(small),
            interact=("spend", "tenure", PLATFORM, REGION),
            adjust=("sessions",),
        ),
        "singleton_adjust_level": refusals_of(
            lambda: bind(rare_adjust), interact=("spend",), adjust=(PLATFORM,)
        ),
        "thin_interacted_level": refusals_of(lambda: bind(rare_interact), interact=(PLATFORM,)),
        "one_unit_spike": refusals_of(lambda: bind(spike), interact=("spend",), adjust=("spike",)),
        "one_unit_spike_interacted": refusals_of(lambda: bind(spike), interact=("spike",)),
        "two_unit_spike_interacted": refusals_of(lambda: bind(spike_pair), interact=("spike",)),
        "covariate_equals_treatment": refusals_of(
            lambda: bind(with_columns(PLAIN, exposed=lambda i: float(PLAIN["variant"][i] == T))),
            interact=("exposed",),
        ),
        "covariate_equals_treatment_adjust": refusals_of(
            lambda: bind(with_columns(PLAIN, exposed=lambda i: float(PLAIN["variant"][i] == T))),
            adjust=("exposed",),
        ),
        "copies_are_pruned": refusals_of(
            lambda: bind(with_columns(PLAIN, spend_copy=PLAIN["spend"])),
            interact=("spend", "spend_copy"),
        ),
        "level_in_one_arm_only": refusals_of(
            lambda: bind(
                with_columns(
                    PLAIN,
                    platform=lambda i: "kiosk" if i % 40 == 1 else PLAIN["platform"][i],
                )
            ),
            interact=(PLATFORM,),
        ),
    }


@call(
    "refuse.clustered_fit",
    "clustered fits: two stores, a duplicated column, a level one store owns, more interactions than stores, exact fits",
)
def _refuse_clustered_fit() -> Any:
    n = len(STORES["user_id"])
    two = cohort(240, 5, clusters=2, slope=3.0)
    four_stores = cohort(240, 5, clusters=4, slope=3.0)
    owned = with_columns(
        STORES,
        platform=lambda i: "kiosk" if STORES["store_id"][i] == "s001" else STORES["platform"][i],
    )
    owned_two = with_columns(
        STORES,
        platform=lambda i: (
            "kiosk" if STORES["store_id"][i] in ("s001", "s003") else STORES["platform"][i]
        ),
    )
    exact = with_columns(
        STORES, revenue=lambda i: 1.0 + 0.5 * STORES["spend"][i] + 2.0 * (STORES["variant"][i] == T)
    )
    exact_interacted = with_columns(
        STORES,
        revenue=lambda i: (
            1.0
            + 0.5 * STORES["spend"][i]
            + (2.0 + 0.25 * STORES["spend"][i]) * (STORES["variant"][i] == T)
        ),
    )
    return {
        "two_stores": refusals_of(lambda: stores(two), bootstrap=BOOT),
        "two_stores_no_covariates": refusals_of(lambda: stores(two), interact=(), bootstrap=BOOT),
        "four_stores": refusals_of(lambda: stores(four_stores), bootstrap=BOOT),
        "four_stores_two_modifiers": refusals_of(
            lambda: stores(four_stores), interact=("spend", "tenure", "sessions"), bootstrap=BOOT
        ),
        "duplicated_column": refusals_of(
            lambda: stores(with_columns(STORES, spend_copy=STORES["spend"])),
            interact=("spend", "spend_copy"),
            bootstrap=BOOT,
        ),
        "level_owned_by_one_store": refusals_of(
            lambda: stores(owned), interact=(PLATFORM,), bootstrap=BOOT
        ),
        "level_owned_by_one_store_adjust": refusals_of(
            lambda: stores(owned), adjust=(PLATFORM,), bootstrap=BOOT
        ),
        "level_owned_by_two_stores": refusals_of(
            lambda: stores(owned_two), interact=(PLATFORM,), bootstrap=BOOT
        ),
        "exact_fit": refusals_of(lambda: stores(exact), bootstrap=BOOT),
        "exact_fit_interacted": refusals_of(lambda: stores(exact_interacted), bootstrap=BOOT),
        "constant_revenue": refusals_of(
            lambda: stores(with_columns(STORES, revenue=[5.0] * n)), bootstrap=BOOT
        ),
        "constant_revenue_within_arms": refusals_of(
            lambda: stores(
                with_columns(STORES, revenue=lambda i: 5.0 + (STORES["variant"][i] == T))
            ),
            bootstrap=BOOT,
        ),
        "store_level_covariate": refusals_of(
            lambda: stores(
                with_columns(STORES, store_size=lambda i: float(int(STORES["store_id"][i][1:]) % 7))
            ),
            interact=("store_size",),
            bootstrap=BOOT,
        ),
        "null_cluster_id": refusals_of(
            lambda: stores(
                with_columns(STORES, store_id=lambda i: None if i == 3 else STORES["store_id"][i])
            ),
            bootstrap=BOOT,
        ),
    }


@call(
    "refuse.types",
    "wrong argument types: a string for a list, non-covariates, swapped arguments, a closed reader",
)
def _refuse_types() -> Any:
    experiment, reader = bind(PLAIN)

    def closed() -> tuple[Any, Any]:
        pair = bind(PLAIN)
        pair[1].close()
        return pair

    return {
        "interact_string": refusals_of(lambda: bind(PLAIN), interact="spend"),
        "interact_none": refusals_of(lambda: bind(PLAIN), interact=None),
        "interact_number": refusals_of(lambda: bind(PLAIN), interact=(1,)),
        "interact_mapping": refusals_of(lambda: bind(PLAIN), interact=({"name": "spend"},)),
        "interact_generator": refusals_of(lambda: bind(PLAIN), interact=iter(["spend"])),
        "adjust_string": refusals_of(lambda: bind(PLAIN), adjust="tenure"),
        "metric_object": refusals_of(lambda: bind(PLAIN), REVENUE),
        "swapped": refusals_of(lambda: (reader, experiment)),
        "reader_twice": refusals_of(lambda: (reader, reader)),
        "experiment_only": refusals_of(lambda: (experiment, None)),
        "another_reader": refusals_of(lambda: (experiment, bind(NULL)[1])),
        "closed_reader": refusals_of(closed),
        "missing_interact": attempt(lambda: estimate_cate(experiment, reader, "revenue")),
        "missing_fraction": attempt(
            lambda: targeting_rule(experiment, reader, "revenue", interact=["spend"])
        ),
        "missing_seed": attempt(
            lambda: select_targeting_rule(
                experiment, reader, "revenue", interact=["spend"], fractions=(0.2, 0.4)
            )
        ),
        "missing_fractions": attempt(
            lambda: select_targeting_rule(experiment, reader, "revenue", interact=["spend"], seed=3)
        ),
        "positional_interact": attempt(
            lambda: estimate_cate(experiment, reader, "revenue", ["spend"])
        ),
        "ard_on_validate": attempt(
            lambda: validate_cate(experiment, reader, "revenue", interact=["spend"], ard=True)
        ),
        "n_groups_on_rule": attempt(
            lambda: targeting_rule(
                experiment, reader, "revenue", interact=["spend"], fraction=0.4, n_groups=3
            )
        ),
        "ard_truthy": read_fit(
            lambda: estimate_cate(experiment, reader, "revenue", interact=["spend"], ard="yes"),
            cols=None,
            points=(),
        ),
    }


@call("refuse.covariate", "Covariate declarations: every accepted form and every refused one")
def _refuse_covariate() -> Any:
    cases: dict[str, Callable[[], Any]] = {
        "name_only": lambda: Covariate(name="spend"),
        "categorical": lambda: Covariate(name="platform", kind="categorical"),
        "knots_int": lambda: Covariate(name="spend", knots=4),
        "knots_one": lambda: Covariate(name="spend", knots=1),
        "knots_tuple": lambda: Covariate(name="spend", knots=(1.0, 2.5)),
        "knots_list": lambda: Covariate(name="spend", knots=[1.0, 2.5]),
        "knots_single_tuple": lambda: Covariate(name="spend", knots=(3,)),
        "knots_zero": lambda: Covariate(name="spend", knots=0),
        "knots_negative": lambda: Covariate(name="spend", knots=-2),
        "knots_true": lambda: Covariate(name="spend", knots=True),
        "knots_float": lambda: Covariate(name="spend", knots=2.0),
        "knots_fractional": lambda: Covariate(name="spend", knots=2.5),
        "knots_empty": lambda: Covariate(name="spend", knots=()),
        "knots_nan": lambda: Covariate(name="spend", knots=(1.0, math.nan)),
        "knots_infinite": lambda: Covariate(name="spend", knots=(1.0, math.inf)),
        "knots_repeated": lambda: Covariate(name="spend", knots=(1.0, 1.0)),
        "knots_unordered": lambda: Covariate(name="spend", knots=(2.0, 1.0)),
        "knots_string": lambda: Covariate(name="spend", knots="4"),
        "categorical_with_knots": lambda: Covariate(name="platform", kind="categorical", knots=2),
        "categorical_with_knot_tuple": lambda: Covariate(
            name="platform", kind="categorical", knots=(1.0,)
        ),
        "unknown_kind": lambda: Covariate(name="spend", kind="ordinal"),
        "missing_name": lambda: Covariate(),
        "name_number": lambda: Covariate(name=3),
        "empty_name": lambda: Covariate(name=""),
        "extra_field": lambda: Covariate(name="spend", scale=2.0),
        "positional": lambda: Covariate("spend"),
        "frozen": lambda: setattr(Covariate(name="spend"), "kind", "categorical"),
        "equal": lambda: Covariate(name="spend") == Covariate(name="spend", kind="continuous"),
        "hashable": lambda: len({Covariate(name="spend"), Covariate(name="spend")}),
        "json_round_trip": lambda: Covariate.model_validate_json(
            Covariate(name="spend", knots=(1.0, 2.5)).model_dump_json()
        ),
    }
    return {name: attempt(make) for name, make in cases.items()}


# --------------------------------------------------------------------------------------
# frames.*: each dataframe library the builders accept, on the same rows
# --------------------------------------------------------------------------------------


@call("frames.libraries", "the same rows as a polars, pandas and pyarrow frame")
def _frames_libraries() -> Any:
    return {
        backend: four(lambda: bind(SAME, backend=backend), interact=("spend", PLATFORM), cols=None)
        for backend in ("polars", "pandas", "pyarrow")
    }


@call(
    "frames.column_types",
    "categorical, dictionary and enum columns, integer unit ids, lazy frames, integer and nullable outcomes",
)
def _frames_column_types() -> Any:
    pandas_frame = pd.DataFrame(SAME)
    pandas_frame["platform"] = pandas_frame["platform"].astype("category")
    arrow = pa.table(SAME)
    arrow = arrow.set_column(
        arrow.schema.get_field_index("platform"), "platform", arrow["platform"].dictionary_encode()
    )
    polars_frame = pl.DataFrame(SAME).with_columns(
        pl.col("platform").cast(pl.Categorical), pl.col("region").cast(pl.Enum(list(REGIONS)))
    )
    integer_ids = with_columns(SAME, user_id=lambda i: i)
    integer_revenue = with_columns(SAME, revenue=lambda i: int(SAME["revenue"][i]))
    nullable = pd.DataFrame(SAME).astype({"spend": "Float64", "sessions": "Int64"})
    with_null = pandas_frame.copy()
    with_null.loc[5, "platform"] = None
    arrow_null = pa.table(
        with_columns(SAME, platform=lambda i: None if i == 5 else SAME["platform"][i])
    )
    arrow_null = arrow_null.set_column(
        arrow_null.schema.get_field_index("platform"),
        "platform",
        arrow_null["platform"].dictionary_encode(),
    )
    model = {"interact": ("spend", PLATFORM), "cols": None}
    return {
        "pandas_category": four(lambda: bind(pandas_frame), **model),
        "pyarrow_dictionary": four(lambda: bind(arrow), **model),
        "polars_categorical_and_enum": four(
            lambda: bind(polars_frame), interact=("spend", PLATFORM, REGION), cols=None
        ),
        "polars_lazy": refusals_of(lambda: bind(pl.DataFrame(SAME).lazy())),
        "integer_unit_ids": four(lambda: bind(integer_ids), **model),
        "integer_revenue": four(lambda: bind(integer_revenue), **model),
        "pandas_nullable": four(lambda: bind(nullable), interact=("spend", "sessions"), cols=None),
        "pandas_category_null": refusals_of(lambda: bind(with_null), interact=(PLATFORM,)),
        "pyarrow_dictionary_null": refusals_of(lambda: bind(arrow_null), interact=(PLATFORM,)),
        "pyarrow_dictionary_null_adjustment": refusals_of(
            lambda: bind(arrow_null, design=observational("platform"))
        ),
    }


# --------------------------------------------------------------------------------------
# edges.*: numeric edges and input order
# --------------------------------------------------------------------------------------


def shuffled(columns: Mapping[str, Sequence[Any]], seed: int = 5) -> dict[str, list[Any]]:
    """The same rows in another order."""
    order = list(range(len(columns["user_id"])))
    random.Random(seed).shuffle(order)
    return {name: [values[i] for i in order] for name, values in columns.items()}


def same_fields(left: Any, right: Any) -> dict[str, Any]:
    """Whether two recorded results agree exactly, and the fields where they do not."""
    a, b = flatten(left), flatten(right)
    differing = sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))
    return {"identical": not differing, "differing_fields": len(differing), "first": differing[:5]}


@call("edges.row_order", "the same rows in another order: unclustered, clustered and observational")
def _edges_row_order() -> Any:
    out = {}
    for name, columns, pair, options in (
        ("plain", SAME, lambda c: bind(c), {}),
        ("stores", SAME_STORES, lambda c: stores(c), {"bootstrap": BOOT}),
        ("rollout", SAME_ROLLOUT, lambda c: rollout(columns=c), {}),
        (
            "store_rollout",
            cohort(240, clusters=40, mixed=True, confounding=0.8),
            lambda c: rollout(columns=c, cluster="store_id"),
            {"bootstrap": BOOT},
        ),
    ):
        ordered = four(lambda: pair(columns), cols=None, **options)
        reordered = four(lambda: pair(shuffled(columns)), cols=None, **options)
        out[name] = {
            "reordered": reordered,
            "against_ordered": {
                operation: same_fields(ordered[operation], reordered[operation])
                for operation in ordered
            },
        }
    return out


@call(
    "edges.offsets",
    "a large constant added to every outcome: 1e6, 1e9, 1e12, 1e15, unclustered and clustered",
)
def _edges_offsets() -> Any:
    out = {}
    for offset in (0.0, 1e6, 1e9, 1e12, 1e15):
        plain = with_columns(SAME, revenue=lambda i: SAME["revenue"][i] + offset)
        clustered = with_columns(SAME_STORES, revenue=lambda i: SAME_STORES["revenue"][i] + offset)
        observed = with_columns(SAME_ROLLOUT, revenue=lambda i: SAME_ROLLOUT["revenue"][i] + offset)
        out[f"offset={offset:g}.plain"] = four(lambda: bind(plain), cols=None)
        out[f"offset={offset:g}.stores"] = four(
            lambda: stores(clustered), bootstrap=BOOT, cols=None
        )
        out[f"offset={offset:g}.rollout"] = four(lambda: rollout(columns=observed), cols=None)
    return out


@call(
    "edges.covariate_offsets",
    "a large constant added to a covariate, and a covariate of neighbouring integers above 2**53",
)
def _edges_covariate_offsets() -> Any:
    big = 2**53
    out = {}
    for offset in (1e6, 1e12, 1e15):
        shifted = with_columns(SAME, spend=lambda i: SAME["spend"][i] + offset)
        out[f"spend_plus_{offset:g}"] = four(lambda: bind(shifted), cols=None)
    integers = with_columns(SAME, sessions=lambda i: big + SAME["sessions"][i])
    out["sessions_above_2**53"] = four(lambda: bind(integers), interact=("sessions",), cols=None)
    out["knots_above_2**53"] = read_fit(
        lambda: estimate_cate(
            *bind(integers),
            "revenue",
            interact=[Covariate(name="sessions", knots=(big + 4.0, big + 8.0))],
        ),
        points=({"sessions": big + 5}, {"sessions": big + 11}),
        cols={"sessions": np.array([big + 1, big + 2, big + 3])},
    )
    return out


@call(
    "edges.integers",
    "outcomes that are neighbouring integers above 2**53, as integers and as floats",
)
def _edges_integers() -> Any:
    big = 2**53
    integer = with_columns(SAME, revenue=lambda i: big + int(round(SAME["revenue"][i])) + (i % 2))
    as_float = with_columns(integer, revenue=lambda i: float(integer["revenue"][i]))
    clustered = with_columns(
        SAME_STORES, revenue=lambda i: big + int(round(SAME_STORES["revenue"][i])) + (i % 2)
    )
    return {
        "integer": four(lambda: bind(integer), cols=None),
        "float": four(lambda: bind(as_float), cols=None),
        "integer_clustered": four(lambda: stores(clustered), bootstrap=BOOT, cols=None),
    }


@call("edges.decimals", "decimal outcome and covariate columns")
def _edges_decimals() -> Any:
    decimal = with_columns(
        SAME,
        revenue=lambda i: Decimal(f"{SAME['revenue'][i]:.2f}"),
        spend=lambda i: Decimal(f"{SAME['spend'][i]:.2f}"),
    )
    rounded = with_columns(
        SAME,
        revenue=lambda i: float(f"{SAME['revenue'][i]:.2f}"),
        spend=lambda i: float(f"{SAME['spend'][i]:.2f}"),
    )
    return {
        "decimal_polars": four(lambda: bind(decimal), cols=None),
        "decimal_covariate_polars": four(
            lambda: bind(with_columns(decimal, revenue=SAME["revenue"])), cols=None
        ),
        "decimal_adjustment_polars": four(
            lambda: bind(
                with_columns(SAME_ROLLOUT, spend=decimal["spend"]), design=observational("spend")
            ),
            interact=("tenure",),
            cols=None,
        ),
        "decimal_pyarrow": four(lambda: bind(decimal, backend="pyarrow"), cols=None),
        "decimal_pandas_objects": four(lambda: bind(decimal, backend="pandas"), cols=None),
        "same_values_as_floats": four(lambda: bind(rounded), cols=None),
    }


@call(
    "edges.scales",
    "outcomes and covariates near overflow and underflow: 1e150, 1e300, 1e307, 1e-150, 1e-300",
)
def _edges_scales() -> Any:
    out = {}
    for scale in (1e150, 1e300, 1e307, 1e-150, 1e-300):
        plain = with_columns(SAME, revenue=lambda i: SAME["revenue"][i] * scale)
        clustered = with_columns(SAME_STORES, revenue=lambda i: SAME_STORES["revenue"][i] * scale)
        observed = with_columns(SAME_ROLLOUT, revenue=lambda i: SAME_ROLLOUT["revenue"][i] * scale)
        covariate = with_columns(SAME, spend=lambda i: SAME["spend"][i] * scale)
        out[f"revenue_x_{scale:g}.plain"] = four(lambda: bind(plain), cols=None)
        out[f"revenue_x_{scale:g}.stores"] = four(
            lambda: stores(clustered), bootstrap=BOOT, cols=None
        )
        out[f"revenue_x_{scale:g}.rollout"] = four(lambda: rollout(columns=observed), cols=None)
        out[f"spend_x_{scale:g}"] = four(lambda: bind(covariate), cols=None)
    return out


# --------------------------------------------------------------------------------------
# arrays.*: the documented lower-level array functions
# --------------------------------------------------------------------------------------

SPEND = [Covariate(name="spend")]


def array_call(function: Callable[..., Any], a: Mapping[str, Any], **options: Any) -> Any:
    """One array function on the arrays of a cohort; ``cluster_ids`` are passed only if asked."""
    clustered = options.pop("clustered", False)
    options.setdefault("interact", SPEND)
    args = [options.pop(name, a[name]) for name in ("y", "d", "cols")]
    if function is not fit_cate:
        args.append(options.pop("unit_ids", a["unit_ids"]))
    if clustered:
        options.setdefault("cluster_ids", a["cluster_ids"])
    return function(*args, **options)


@call(
    "arrays.four",
    "the four array functions on the plain, clustered and null cohorts: the numbers the facade reports",
)
def _arrays_four() -> Any:
    out = {}
    for name, columns, options in (
        ("plain", PLAIN, {}),
        ("null", NULL, {}),
        (
            "stores",
            STORES,
            {"clustered": True, "intervention_grain": "cluster"},
        ),
    ):
        a = arrays(columns)
        boot = {"bootstrap_seed": 7, "bootstrap_repetitions": 199} if options else {}
        ids = NEW_STORES if options else None
        out[name] = {
            "fit": read_fit(lambda: array_call(fit_cate, a, **options), cluster_ids=ids),
            "validate": attempt(lambda: array_call(validate_cate_arrays, a, **options, **boot)),
            "rule": read_rule(
                lambda: array_call(targeting_rule_arrays, a, fraction=0.4, **options, **boot),
                cluster_ids=ids,
            ),
            "select": read_selection(
                lambda: array_call(
                    select_targeting_rule_arrays,
                    a,
                    fractions=(0.2, 0.4, 0.6),
                    seed=3,
                    **options,
                    **boot,
                ),
                cluster_ids=ids,
            ),
        }
    return out


@call(
    "arrays.options",
    "options only the array functions take: n_groups on the policy calls, arm_summary, bootstrap_seed and repetitions",
)
def _arrays_options() -> Any:
    a, s = arrays(PLAIN), arrays(STORES)
    return {
        "rule_n_groups_3": read_rule(
            lambda: array_call(targeting_rule_arrays, a, fraction=0.4, n_groups=3), cols=None
        ),
        "rule_n_groups_1": read_rule(
            lambda: array_call(targeting_rule_arrays, a, fraction=0.4, n_groups=1), cols=None
        ),
        "select_n_groups_3": read_selection(
            lambda: array_call(
                select_targeting_rule_arrays, a, fractions=(0.2, 0.4), seed=3, n_groups=3
            ),
            cols=None,
        ),
        "validate_score_summary": attempt(
            lambda: array_call(validate_cate_arrays, a, arm_summary="score")
        ),
        "rule_score_summary": read_rule(
            lambda: array_call(targeting_rule_arrays, a, fraction=0.4, arm_summary="score"),
            cols=None,
        ),
        "select_score_summary": read_selection(
            lambda: array_call(
                select_targeting_rule_arrays, a, fractions=(0.2, 0.4), seed=3, arm_summary="score"
            ),
            cols=None,
        ),
        "clustered_score_summary": read_rule(
            lambda: array_call(
                targeting_rule_arrays,
                s,
                fraction=0.4,
                clustered=True,
                arm_summary="score",
                bootstrap_seed=7,
                bootstrap_repetitions=199,
            ),
            cols=None,
        ),
        "clustered_select_score_summary": read_selection(
            lambda: array_call(
                select_targeting_rule_arrays,
                s,
                fractions=(0.2, 0.4),
                seed=3,
                clustered=True,
                arm_summary="score",
                bootstrap_seed=7,
                bootstrap_repetitions=199,
            ),
            cols=None,
        ),
        "unknown_arm_summary": attempt(
            lambda: array_call(validate_cate_arrays, a, arm_summary="median")
        ),
        "bootstrap_seed_negative": attempt(
            lambda: array_call(validate_cate_arrays, s, clustered=True, bootstrap_seed=-1)
        ),
        "bootstrap_repetitions_1": attempt(
            lambda: array_call(
                targeting_rule_arrays, s, fraction=0.4, clustered=True, bootstrap_repetitions=1
            )
        ),
        "bootstrap_repetitions_float": attempt(
            lambda: array_call(
                select_targeting_rule_arrays,
                s,
                fractions=(0.2,),
                seed=3,
                clustered=True,
                bootstrap_repetitions=50.0,
            )
        ),
        "bootstrap_unclustered_invalid": attempt(
            lambda: array_call(validate_cate_arrays, a, bootstrap_repetitions=1)
        ),
        "fit_string_interact": attempt(lambda: array_call(fit_cate, a, interact=["spend"])),
        "fit_ard": read_fit(lambda: array_call(fit_cate, a, ard=True), cols=None),
        "fit_alpha_outside": attempt(lambda: array_call(fit_cate, a, alpha=1.0)),
    }


@call(
    "arrays.guards",
    "array inputs the functions refuse: shapes, identifiers, non-binary treatment, non-finite outcomes, mismatched rows",
)
def _arrays_guards() -> Any:
    a = arrays(SAME)
    n = a["y"].size
    numeric_ids = np.arange(n)
    duplicate = a["unit_ids"].copy()
    duplicate[1] = duplicate[0]
    three_valued = a["d"].copy()
    three_valued[:3] = 2.0
    nan_d = a["d"].copy()
    nan_d[0] = np.nan
    nan_y = a["y"].copy()
    nan_y[0] = np.nan
    short_cols = {name: values[:-1] for name, values in a["cols"].items()}
    dated = dict(a["cols"], joined=np.arange(n).astype("datetime64[D]"))
    mixed = dict(a["cols"], mixed=np.array([1.0 if i % 2 else "x" for i in range(n)], dtype=object))
    numeric_objects = dict(
        a["cols"], objects=np.array([float(i % 5) for i in range(n)], dtype=object)
    )
    pandas_na = dict(
        a["cols"], gaps=np.array([pd.NA if i == 0 else "x" for i in range(n)], dtype=object)
    )
    huge_integers = dict(
        a["cols"], huge=np.array([10**400 if i == 0 else i for i in range(n)], dtype=object)
    )
    functions: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
        "fit": (fit_cate, {}),
        "validate": (validate_cate_arrays, {}),
        "rule": (targeting_rule_arrays, {"fraction": 0.4}),
        "select": (select_targeting_rule_arrays, {"fractions": (0.2, 0.4), "seed": 3}),
    }
    cases: dict[str, dict[str, Any]] = {
        "y_two_dimensional": {"y": a["y"].reshape(-1, 2)},
        "d_short": {"d": a["d"][:-1]},
        "unit_ids_short": {"unit_ids": a["unit_ids"][:-1]},
        "unit_ids_numeric": {"unit_ids": numeric_ids},
        "unit_ids_duplicate": {"unit_ids": duplicate},
        "unit_ids_bytes": {"unit_ids": np.array([f"u{i}".encode() for i in range(n)])},
        "cluster_ids_short": {"cluster_ids": a["cluster_ids"][:-1]},
        "cluster_ids_numeric": {"cluster_ids": numeric_ids % 20},
        "y_nan": {"y": nan_y},
        "d_three_valued": {"d": three_valued},
        "d_nan": {"d": nan_d},
        "d_boolean": {"d": a["d"].astype(bool)},
        "alpha_outside": {"alpha": 0.0},
        "covariate_rows": {"cols": short_cols},
        "covariate_absent": {"cols": {"tenure": a["cols"]["tenure"]}},
        "covariate_two_dimensional": {
            "cols": dict(a["cols"], spend=a["cols"]["spend"].reshape(-1, 2))
        },
        "adjustment_absent": {"adjustment": ("nope",)},
        "adjustment_date": {"cols": dated, "adjustment": ("joined",)},
        "adjustment_mixed_objects": {"cols": mixed, "adjustment": ("mixed",)},
        "adjustment_numeric_objects": {"cols": numeric_objects, "adjustment": ("objects",)},
        "adjustment_pandas_na": {"cols": pandas_na, "adjustment": ("gaps",)},
        "adjustment_huge_integers": {"cols": huge_integers, "adjustment": ("huge",)},
        "adjustment_rows": {
            "cols": dict(a["cols"], tenure=a["cols"]["tenure"][:-1]),
            "adjustment": ("tenure",),
        },
        "intervention_grain_unknown": {"intervention_grain": "store"},
        "cluster_grain_without_ids": {"intervention_grain": "cluster"},
        "cluster_weight_unknown": {"cluster_weight": "size"},
        "equal_weight_without_ids": {"cluster_weight": "equal"},
        "deploy_cluster_without_ids": {"deploy_grain": "cluster"},
        "deploy_grain_unknown": {"deploy_grain": "store"},
    }
    out: dict[str, Any] = {}
    for case, changes in cases.items():
        out[case] = {}
        for name, (function, extra) in functions.items():
            options = {**extra, **changes}
            if function is fit_cate and options.keys() & {"unit_ids", "adjustment", "deploy_grain"}:
                continue
            if function is validate_cate_arrays and "deploy_grain" in options:
                continue
            try:
                array_call(function, a, **options)
            except Exception as error:
                out[case][name] = {"$raised": raised(error)}
            else:
                out[case][name] = "accepted"
    return out


def trimming_psi(keep: Callable[[Any, Any, Any], Any]) -> Callable[..., Any]:
    """A caller-supplied score that keeps the rows ``keep(y, d, unit_ids)`` marks."""

    def psi_fn(y: Any, d: Any, X: Any, unit_ids: Any, cluster_ids: Any) -> Any:
        pbar = float(d.mean())
        psi = (y - float(y.mean())) * (d - pbar) / (pbar * (1.0 - pbar))
        return psi, np.asarray(keep(y, d, unit_ids), dtype=bool)

    return psi_fn


@call(
    "arrays.custom_score",
    "caller-supplied psi_fn: trimming rows, emptying an arm, trimming part of a cluster, clustered and unclustered",
)
def _arrays_custom_score() -> Any:
    a, s = arrays(SAME), arrays(SAME_STORES)
    every_fifth = trimming_psi(lambda y, d, ids: np.array([int(u[1:]) % 5 != 0 for u in ids]))
    keep_all = trimming_psi(lambda y, d, ids: np.ones(y.shape))
    drop_treated = trimming_psi(lambda y, d, ids: d == 0.0)
    drop_all = trimming_psi(lambda y, d, ids: np.zeros(y.shape))
    functions: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
        "validate": (validate_cate_arrays, {}),
        "rule": (targeting_rule_arrays, {"fraction": 0.4}),
        "select": (select_targeting_rule_arrays, {"fractions": (0.2, 0.4), "seed": 3}),
    }
    cases: dict[str, tuple[Mapping[str, Any], dict[str, Any]]] = {
        "trim_every_fifth": (a, {"psi_fn": every_fifth}),
        "keep_all_welch_summary": (a, {"psi_fn": keep_all, "arm_summary": "welch"}),
        "drop_treated": (a, {"psi_fn": drop_treated}),
        "drop_all": (a, {"psi_fn": drop_all}),
        "clustered_keep_all": (s, {"psi_fn": keep_all, "clustered": True}),
        "clustered_trim_unit_deploy": (s, {"psi_fn": every_fifth, "clustered": True}),
        "clustered_trim_cluster_deploy": (
            s,
            {"psi_fn": every_fifth, "clustered": True, "intervention_grain": "cluster"},
        ),
        "clustered_categorical_adjustment": (
            s,
            {"psi_fn": keep_all, "clustered": True, "adjustment": ("platform", "spend")},
        ),
    }
    out: dict[str, Any] = {}
    for case, (source, changes) in cases.items():
        out[case] = {}
        for name, (function, extra) in functions.items():
            options = {"arm_summary": "score", **extra, **changes}
            if options.get("clustered"):
                options |= {"bootstrap_seed": 7, "bootstrap_repetitions": 99}
            out[case][name] = attempt(
                lambda: array_call(function, source, include_evaluation_population=False, **options)
            )
    wrong: dict[str, Callable[..., Any]] = {
        "returns_array_only": lambda y, d, X, unit_ids, cluster_ids: y,
        "wrong_length": lambda y, d, X, unit_ids, cluster_ids: (
            y[:-1],
            np.ones(y.size - 1, dtype=bool),
        ),
        "nan_scores": lambda y, d, X, unit_ids, cluster_ids: (
            np.full(y.shape, np.nan),
            np.ones(y.shape, dtype=bool),
        ),
        "four_arguments": lambda y, d, X, unit_ids: (y, np.ones(y.shape, dtype=bool)),
        "raises": lambda y, d, X, unit_ids, cluster_ids: 1 / 0,
        "constant_scores": lambda y, d, X, unit_ids, cluster_ids: (
            np.ones(y.shape),
            np.ones(y.shape, dtype=bool),
        ),
    }
    for name, psi_fn in wrong.items():
        out[f"malformed.{name}"] = attempt(
            lambda: array_call(validate_cate_arrays, a, psi_fn=psi_fn, arm_summary="score")
        )
    out["not_callable"] = attempt(lambda: array_call(validate_cate_arrays, a, psi_fn=None))
    return out


@call(
    "arrays.clustered_fit",
    "fit_cate with cluster_ids: one cluster, equal weights, singletons, integer ids, a cluster count above the rows",
)
def _arrays_clustered_fit() -> Any:
    a = arrays(SAME)
    n = a["y"].size
    return {
        "one_cluster": attempt(lambda: array_call(fit_cate, a, cluster_ids=np.array(["only"] * n))),
        "two_clusters": attempt(
            lambda: array_call(fit_cate, a, cluster_ids=np.array([f"c{i % 2}" for i in range(n)]))
        ),
        "every_unit_its_own": read_fit(
            lambda: array_call(fit_cate, a, cluster_ids=a["unit_ids"]), cols=None
        ),
        "every_unit_its_own_equal": read_fit(
            lambda: array_call(fit_cate, a, cluster_ids=a["unit_ids"], cluster_weight="equal"),
            cols=None,
        ),
        "integer_ids": read_fit(
            lambda: array_call(fit_cate, a, cluster_ids=np.arange(n) % 30), cols=None
        ),
        "mixed_arm_clusters_equal": read_fit(
            lambda: array_call(
                fit_cate,
                a,
                cluster_ids=np.array([f"c{i % 7 + i % 3:02d}" for i in range(n)]),
                cluster_weight="equal",
            ),
            cols=None,
        ),
        "ids_two_dimensional": attempt(
            lambda: array_call(fit_cate, a, cluster_ids=np.arange(n).reshape(-1, 2))
        ),
        "ids_with_null": attempt(
            lambda: array_call(
                fit_cate,
                a,
                cluster_ids=np.array(
                    [None if i == 0 else f"c{i % 30}" for i in range(n)], dtype=object
                ),
            )
        ),
        "cluster_grain": read_fit(
            lambda: array_call(
                fit_cate, a, cluster_ids=np.arange(n) % 30, intervention_grain="cluster"
            ),
            cols={"spend": NEW["spend"]},
            cluster_ids=NEW_STORES,
        ),
    }


# --------------------------------------------------------------------------------------
# saved.*: what is carried in a saved rule, selection, validation and scoring state
# --------------------------------------------------------------------------------------


def edited(model: Any, text: str, path: Sequence[Any], value: Any) -> Any:
    """Reload ``text`` as ``model`` after setting one JSON field; ``...`` deletes it."""
    data = json.loads(text)
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return model.model_validate_json(json.dumps(data))


@call(
    "saved.rule_sequence",
    "a rule saved as JSON, reloaded, used and saved again three times; then used once more after its last save",
)
def _saved_rule_sequence() -> Any:
    out: dict[str, Any] = {}
    for name, make, ids in (
        (
            "unit",
            lambda: targeting_rule(
                *bind(PLAIN), "revenue", interact=["spend", PLATFORM], fraction=0.4
            ),
            None,
        ),
        (
            "cluster",
            lambda: targeting_rule(
                *stores(), "revenue", interact=["spend"], fraction=0.4, bootstrap=BOOT
            ),
            NEW_STORES,
        ),
        (
            "failed_gate",
            lambda: targeting_rule(*bind(NULL), "revenue", interact=["spend"], fraction=0.4),
            None,
        ),
    ):
        rule = make()
        first = rule.model_dump_json()
        steps: dict[str, Any] = {"0_saved": first}
        current, text = rule, first
        for generation in (1, 2, 3):
            current = TargetingRule.model_validate_json(text)
            again = current.model_dump_json()
            steps[f"{generation}_reloaded"] = {
                "same_json_as_first": again == first,
                "equals_previous_object": current == TargetingRule.model_validate_json(text),
                "report_context": current.report_context,
                "validation_report_context": current.validation.report_context,
                "predict": attempt(lambda: current.predict(NEW, cluster_ids=ids)),
            }
            text = again
        steps["4_after_last_save"] = {
            "predict_reversed_roster": attempt(
                lambda: current.predict(
                    {k: v[::-1] for k, v in NEW.items()},
                    cluster_ids=None if ids is None else ids[::-1],
                )
            ),
            "as_cell": attempt(lambda: current.as_cell(created_at=STAMP)),
            "python_dump_reload": attempt(
                lambda: (
                    TargetingRule.model_validate(current.model_dump()).model_dump_json() == first
                )
            ),
            "pickle_reload": attempt(
                lambda: pickle.loads(pickle.dumps(current)).model_dump_json() == first
            ),
            "deepcopy_reload": attempt(lambda: copy.deepcopy(current).model_dump_json() == first),
        }
        out[name] = steps
    return out


@call(
    "saved.rule_refused",
    "a saved rule edited before reload: every disagreement the model refuses, and edits it accepts",
)
def _saved_rule_refused() -> Any:
    unit = targeting_rule(
        *bind(PLAIN), "revenue", interact=["spend", PLATFORM], fraction=0.4
    ).model_dump_json()
    cluster = targeting_rule(
        *stores(), "revenue", interact=["spend"], fraction=0.4, bootstrap=BOOT
    ).model_dump_json()
    selection = select_targeting_rule(
        *bind(PLAIN), "revenue", interact=["spend"], fractions=(0.2, 0.4), seed=3
    ).model_dump_json()
    edits: dict[str, tuple[str, Sequence[Any], Any]] = {
        "threshold_moved": (unit, ("threshold",), 0.0),
        "threshold_removed_on_target": (unit, ("threshold",), None),
        "score_cutoff_moved": (unit, ("score_cutoff",), 0.0),
        "score_cutoff_removed": (unit, ("score_cutoff",), None),
        "threshold_and_cutoff_removed": (unit, ("score_cutoff",), ...),
        "fraction_above_one": (unit, ("fraction",), 1.5),
        "fraction_changed": (unit, ("fraction",), 0.1),
        "achieved_fraction_above_one": (unit, ("achieved_fraction",), 1.5),
        "recommendation_unknown": (unit, ("recommendation",), "maybe"),
        "recommendation_flipped": (unit, ("recommendation",), "simple"),
        "budget_rule_swapped": (unit, ("budget_rule",), "whole_cluster_prefix"),
        "deploy_grain_cluster_without_clusters": (unit, ("deploy_grain",), "cluster"),
        "intervention_grain_cluster_without_clusters": (unit, ("intervention_grain",), "cluster"),
        "cluster_weight_equal_without_clusters": (unit, ("cluster_weight",), "equal"),
        "n_clusters_added": (unit, ("n_clusters",), 12),
        "validation_n_clusters_added": (unit, ("validation", "n_clusters"), 12),
        "validation_n_clusters_above_holdout": (unit, ("validation", "n_clusters"), 10**6),
        "validation_passed_flipped": (unit, ("validation", "passed"), False),
        "validation_alpha_changed": (unit, ("validation", "alpha"), 0.5),
        "validation_removed": (unit, ("validation",), ...),
        "score_state_removed": (unit, ("score_state",), ...),
        "coefficients_shortened": (unit, ("score_state", "coefficients"), [1.0]),
        "coefficient_not_finite": (unit, ("score_state", "intercept"), "Infinity"),
        "scale_zero": (unit, ("score_state", "basis", "transforms", 0, "scale"), 0.0),
        "scale_missing": (unit, ("score_state", "basis", "transforms", 0, "scale"), None),
        "mean_missing": (unit, ("score_state", "basis", "transforms", 0, "mean"), None),
        "levels_duplicated": (
            unit,
            ("score_state", "basis", "transforms", 1, "levels"),
            ["web", "web", "ios"],
        ),
        "levels_single": (unit, ("score_state", "basis", "transforms", 1, "levels"), ["web"]),
        "transform_duplicated_name": (
            unit,
            ("score_state", "basis", "transforms", 1, "name"),
            "spend",
        ),
        "required_columns_changed": (unit, ("required_columns",), ["tenure"]),
        "unknown_field_added": (unit, ("note",), "edited"),
        "cluster.n_clusters_changed": (cluster, ("n_clusters",), 3),
        "cluster.n_clusters_removed": (cluster, ("n_clusters",), None),
        "cluster.deploy_unit": (cluster, ("deploy_grain",), "unit"),
        "cluster.budget_rule_swapped": (cluster, ("budget_rule",), "unit_threshold"),
        "cluster.achieved_above_requested": (cluster, ("achieved_fraction",), 0.9),
        "cluster.cluster_weight_changed": (cluster, ("cluster_weight",), "equal"),
        "cluster.fraction_lowered": (cluster, ("fraction",), 0.1),
        "cluster.bootstrap_seed_changed": (cluster, ("bootstrap_seed",), 99),
        "selection_as_rule": (selection, ("seed",), 3),
    }
    out = {
        name: attempt(lambda: edited(TargetingRule, text, path, value))
        for name, (text, path, value) in edits.items()
    }
    out["truncated_json"] = attempt(
        lambda: TargetingRule.model_validate_json(unit[: len(unit) // 2])
    )
    out["empty_object"] = attempt(lambda: TargetingRule.model_validate_json("{}"))
    out["frozen"] = attempt(
        lambda: setattr(TargetingRule.model_validate_json(unit), "fraction", 0.9)
    )
    out["accepted_edit_predicts"] = attempt(
        lambda: edited(TargetingRule, unit, ("fraction",), 0.1).predict(NEW)
    )
    return out


@call("saved.selection", "a selection saved and reloaded, and the edits its model refuses")
def _saved_selection() -> Any:
    selection = select_targeting_rule(
        *bind(SAME),
        "revenue",
        interact=["spend"],
        fractions=(0.2, 0.4, 0.6),
        seed=3,
        include_evaluation_population=True,
    )
    text = selection.model_dump_json()
    chosen = selection.selected_fraction
    other = next(f for f in selection.fractions if f != chosen)
    edits: dict[str, tuple[Sequence[Any], Any]] = {
        "selected_not_in_grid": (("selected_fraction",), 0.5),
        "selected_differs_from_rule": (("selected_fraction",), other),
        "grid_reordered": (("fractions",), [0.6, 0.4, 0.2]),
        "grid_shortened": (("fractions",), [chosen]),
        "inner_row_removed": (("inner",), []),
        "seed_changed": (("seed",), 4),
        "snapshot_split_changed": (
            ("rule", "validation", "evaluation_population", "split"),
            "honest",
        ),
        "cluster_weight_added": (("cluster_weight",), "equal"),
        "n_folds_changed": (("n_folds",), 2),
        "cost_changed": (("cost_per_treated",), 9.0),
        "rule_removed": (("rule",), ...),
    }
    return {
        "reloaded_same_json": attempt(
            lambda: TargetingSelection.model_validate_json(text).model_dump_json() == text
        ),
        "reloaded_predict": attempt(
            lambda: TargetingSelection.model_validate_json(text).rule.predict(NEW)
        ),
        "as_cell": attempt(lambda: selection.as_cell(created_at=STAMP)),
        "reloaded_as_cell": attempt(
            lambda: TargetingSelection.model_validate_json(text).as_cell(created_at=STAMP)
        ),
        **{
            name: attempt(lambda: edited(TargetingSelection, text, path, value))
            for name, (path, value) in edits.items()
        },
    }


@call(
    "saved.evaluation_population",
    "a saved validation with its evaluation population: reload, and every inconsistency the roster refuses",
)
def _saved_evaluation_population() -> Any:
    small = cohort(120, slope=3.0)
    plain = validate_cate(
        *bind(small), "revenue", interact=["spend"], include_evaluation_population=True
    ).model_dump_json()
    observed = validate_cate(
        *rollout(columns=cohort(120, confounding=0.8), cluster="store_id"),
        "revenue",
        interact=["spend"],
        include_evaluation_population=True,
        bootstrap=BOOT,
    ).model_dump_json()
    population = ("evaluation_population",)
    roster = json.loads(plain)["evaluation_population"]
    frozen = json.loads(observed)["evaluation_population"]
    n = len(roster["unit_ids"])
    edits: dict[str, tuple[str, Sequence[Any], Any]] = {
        "unit_removed": (plain, (*population, "unit_ids"), roster["unit_ids"][:-1]),
        "unit_duplicated": (plain, (*population, "unit_ids"), [roster["unit_ids"][0]] * n),
        "weights_shortened": (plain, (*population, "base_weights"), roster["base_weights"][:-1]),
        "weight_zero": (plain, (*population, "base_weights"), [0.0] + roster["base_weights"][1:]),
        "weight_changed": (
            plain,
            (*population, "base_weights"),
            [2.0] + roster["base_weights"][1:],
        ),
        "weighting_equal_without_clusters": (plain, (*population, "weighting"), "equal"),
        "split_outer_without_seed": (plain, (*population, "split"), "outer"),
        "seed_on_honest_split": (plain, (*population, "seed"), 3),
        "retention_trimmed_without_overlap": (plain, (*population, "retention"), "overlap_trimmed"),
        "overlap_without_trimming": (plain, (*population, "overlap"), "overlap_subpopulation"),
        "score_method_frozen_without_nuisances": (
            plain,
            (*population, "score_method"),
            "frozen_dr",
        ),
        "nuisances_on_ipw": (plain, (*population, "nuisance_predictions"), [[0.5] * n] * 3),
        "cluster_ids_added": (plain, (*population, "cluster_ids"), ["c"] * n),
        "unknown_field": (plain, (*population, "note"), "edited"),
        "empty_roster": (plain, (*population, "unit_ids"), []),
        "n_holdout_changed": (plain, ("n_holdout",), n + 1),
        "population_label_added": (plain, ("population",), "overlap_subpopulation"),
        "cluster_weight_changed": (plain, ("cluster_weight",), "equal"),
        "frozen.nuisance_row_removed": (
            observed,
            (*population, "nuisance_predictions"),
            frozen["nuisance_predictions"][:2],
        ),
        "frozen.nuisance_shortened": (
            observed,
            (*population, "nuisance_predictions"),
            [row[:-1] for row in frozen["nuisance_predictions"]],
        ),
        "frozen.nuisance_not_finite": (
            observed,
            (*population, "nuisance_predictions", 1, 0),
            "NaN",
        ),
        "frozen.propensity_one": (observed, (*population, "nuisance_predictions", 0, 0), 1.0),
        "frozen.score_method_custom": (observed, (*population, "score_method"), "custom"),
        "frozen.cluster_ids_removed": (observed, (*population, "cluster_ids"), None),
        "frozen.cluster_relabelled": (
            observed,
            (*population, "cluster_ids"),
            ["one"] * len(frozen["unit_ids"]),
        ),
        "frozen.n_clusters_changed": (observed, ("n_clusters",), 2),
    }
    out = {
        "plain_reloaded_same_json": attempt(
            lambda: CateValidation.model_validate_json(plain).model_dump_json() == plain
        ),
        "frozen_reloaded_same_json": attempt(
            lambda: CateValidation.model_validate_json(observed).model_dump_json() == observed
        ),
        "roster_alone": attempt(lambda: CateEvaluationPopulation.model_validate(roster)),
    }
    for name, (text, path, value) in edits.items():
        out[name] = attempt(lambda: edited(CateValidation, text, path, value))
    return out


@call(
    "saved.score_state",
    "CateScoreState: saved, reloaded and scored; states the model refuses; scoring refusals",
)
def _saved_score_state() -> Any:
    fit = estimate_cate(
        *bind(PLAIN), "revenue", interact=["spend", PLATFORM, Covariate(name="tenure", knots=2)]
    )
    state = fit.score_state
    text = state.model_dump_json()
    constant = estimate_cate(*bind(PLAIN), "revenue", interact=[]).score_state
    huge = edited(CateScoreState, text, ("coefficients", 0), 1e308)
    return {
        "state": attempt(lambda: state),
        "reloaded_scores": attempt(lambda: CateScoreState.model_validate_json(text).score(NEW)),
        "same_as_fit_scores": attempt(
            lambda: bool(np.array_equal(state.score(NEW), fit.score(NEW)))
        ),
        "missing_column": attempt(lambda: state.score({"spend": NEW["spend"]})),
        "ragged_columns": attempt(lambda: state.score(dict(NEW, tenure=NEW["tenure"][:-1]))),
        "empty_columns": attempt(
            lambda: state.score({name: values[:0] for name, values in NEW.items()})
        ),
        "not_finite_score": attempt(lambda: huge.score(dict(NEW, spend=NEW["spend"] * 1e300))),
        "constant_state": attempt(lambda: constant),
        "constant_scores_without_columns": attempt(lambda: constant.score({})),
        "constant_scores_with_columns": attempt(lambda: constant.score({"spend": NEW["spend"]})),
        "means_shortened": attempt(lambda: edited(CateScoreState, text, ("means",), [0.0])),
        "mean_not_finite": attempt(lambda: edited(CateScoreState, text, ("means", 0), "NaN")),
        "knot_not_finite": attempt(
            lambda: edited(CateScoreState, text, ("basis", "transforms", 2, "knots", 0), "Infinity")
        ),
        "scale_negative": attempt(
            lambda: edited(CateScoreState, text, ("basis", "transforms", 0, "scale"), -1.0)
        ),
        "intercept_not_finite": attempt(
            lambda: edited(CateScoreState, text, ("intercept",), "NaN")
        ),
        "kind_unknown": attempt(
            lambda: edited(CateScoreState, text, ("basis", "transforms", 0, "kind"), "ordinal")
        ),
    }


# --------------------------------------------------------------------------------------
# cell.* and render.*: the result cell each report converts to, and how each result prints
# --------------------------------------------------------------------------------------


@call(
    "cell.reports",
    "as_cell() of the four reports from the facade, clustered and observational; refused without a facade",
)
def _cell_reports() -> Any:
    out: dict[str, Any] = {}
    for name, pair, options in (
        ("plain", lambda: bind(SAME), {}),
        ("stores", lambda: stores(SAME_STORES), {"bootstrap": BOOT}),
        ("rollout", lambda: rollout(columns=SAME_ROLLOUT), {}),
    ):
        experiment, reader = pair()
        operations: dict[str, Callable[[], Any]] = {
            "estimate": lambda: estimate_cate(experiment, reader, "revenue", interact=["spend"]),
            "validate": lambda: validate_cate(
                experiment, reader, "revenue", interact=["spend"], **options
            ),
            "rule": lambda: targeting_rule(
                experiment,
                reader,
                "revenue",
                interact=["spend"],
                fraction=0.4,
                **options,
            ),
            "select": lambda: select_targeting_rule(
                experiment,
                reader,
                "revenue",
                interact=["spend"],
                fractions=(0.2, 0.4),
                seed=3,
                **options,
            ),
        }
        out[name] = {
            operation: attempt(lambda: make().as_cell(created_at=STAMP))
            for operation, make in operations.items()
        }
    a = arrays(SAME)
    out["arrays"] = {
        "fit": attempt(lambda: array_call(fit_cate, a).as_cell(created_at=STAMP)),
        "validate": attempt(lambda: array_call(validate_cate_arrays, a).as_cell(created_at=STAMP)),
        "rule": attempt(
            lambda: array_call(targeting_rule_arrays, a, fraction=0.4).as_cell(created_at=STAMP)
        ),
        "select": attempt(
            lambda: array_call(
                select_targeting_rule_arrays, a, fractions=(0.2, 0.4), seed=3
            ).as_cell(created_at=STAMP)
        ),
    }
    return out


def printed(value: Any) -> dict[str, Any]:
    """How a result prints: ``repr``, ``str`` and the fields a rich console is handed."""
    return {
        "repr": repr(value),
        "str_is_repr": str(value) == repr(value),
        "rich": [list(item) if isinstance(item, tuple) else item for item in value.__rich_repr__()],
    }


@call(
    "render.reports",
    "repr of validations, rules and their rows: passed and failed gates, clusters, unavailable numbers, trimming",
)
def _render_reports() -> Any:
    rules = {
        "passed": lambda: targeting_rule(*bind(PLAIN), "revenue", interact=["spend"], fraction=0.4),
        "failed": lambda: targeting_rule(*bind(NULL), "revenue", interact=["spend"], fraction=0.4),
        "empty_policy": lambda: targeting_rule(
            *bind(PLAIN), "revenue", interact=["spend"], fraction=0.0
        ),
        "tied_scores": lambda: targeting_rule(
            *bind(PLAIN), "revenue", interact=[PLATFORM], fraction=0.4
        ),
        "stores": lambda: targeting_rule(
            *stores(), "revenue", interact=["spend"], fraction=0.4, bootstrap=BOOT
        ),
        "stores_constant_score": lambda: targeting_rule(
            *stores(), "revenue", interact=[], fraction=0.4, bootstrap=BOOT
        ),
        "stores_unavailable": lambda: targeting_rule(
            *stores(cohort(96, 5, clusters=8, slope=3.0, between=0.5)),
            "revenue",
            interact=["spend"],
            fraction=0.4,
            bootstrap=BOOT,
        ),
        "stores_flat_holdout": lambda: targeting_rule(
            *stores(
                with_columns(
                    STORES,
                    revenue=lambda i: (
                        3.0 if honest_half(STORES["store_id"][i]) else STORES["revenue"][i]
                    ),
                )
            ),
            "revenue",
            interact=["spend"],
            fraction=0.4,
            bootstrap=BOOT,
        ),
        "stores_tail_resolution": lambda: targeting_rule(
            *stores(),
            "revenue",
            interact=["spend"],
            fraction=0.4,
            bootstrap=ClusterBootstrap(seed=7, repetitions=2),
        ),
        "trimmed": lambda: targeting_rule(
            *rollout(columns=SAME_ROLLOUT, overlap="trim", min_propensity=0.3),
            "revenue",
            interact=["spend", PLATFORM],
            fraction=0.4,
        ),
    }
    out: dict[str, Any] = {}
    for name, make in rules.items():

        def rendered(make: Callable[[], Any] = make) -> Any:
            rule = make()
            validation = rule.validation
            return {
                "rule": printed(rule),
                "validation": printed(validation),
                "groups": [printed(group) for group in validation.groups],
                "clan": [printed(row) for row in validation.clan],
                "autoc": repr(validation.autoc),
                "holdout_ate": repr(validation.holdout_ate),
            }

        out[name] = attempt(rendered)
    out["selection"] = attempt(
        lambda: repr(
            select_targeting_rule(
                *bind(PLAIN), "revenue", interact=["spend"], fractions=(0.2, 0.4), seed=3
            )
        )
    )
    out["fit"] = attempt(lambda: repr(estimate_cate(*bind(PLAIN), "revenue", interact=["spend"])))
    out["covariate"] = attempt(lambda: repr(Covariate(name="spend", knots=2)))
    out["bootstrap"] = attempt(lambda: repr(BOOT))
    return out


# --------------------------------------------------------------------------------------
# directed.*: cases aimed at one behaviour that the groups above see once or not at all
# --------------------------------------------------------------------------------------


@call(
    "directed.exports",
    "prune_gram and DesignSpec, exported beside the array functions, and core_operations, an internal"
    " hook of the package that a rewrite need not carry",
)
def _directed_exports() -> Any:
    gram = np.array(
        [[4.0, 2.0, 6.0, 0.0], [2.0, 3.0, 5.0, 0.0], [6.0, 5.0, 11.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    names = ("intercept", "d", "sum", "zero")
    spec = DesignSpec.fit(
        {
            "spend": np.array([1.0, 2.0, 4.0, 9.0]),
            "platform": np.array(["web", "ios", "web", "tv"]),
        },
        [Covariate(name="spend", knots=1), PLATFORM],
    )
    operations = core_operations()
    return {
        "prune": attempt(lambda: prune_gram(gram, names)),
        "prune_nothing_protected": attempt(lambda: prune_gram(gram, names, protect=0)),
        "prune_loose_tolerance": attempt(lambda: prune_gram(gram, names, tol=0.9)),
        "prune_protected_collinear": attempt(lambda: prune_gram(gram, names, protect=3)),
        "prune_protected_zero": attempt(
            lambda: prune_gram(gram[::-1, ::-1], names[::-1], protect=1)
        ),
        "prune_not_square": attempt(lambda: prune_gram(gram[:3], names)),
        "prune_names_short": attempt(lambda: prune_gram(gram, names[:2])),
        "spec": attempt(lambda: spec),
        "spec_columns": attempt(spec.column_names),
        "spec_transform": attempt(
            lambda: spec.transform(
                {"spend": np.array([0.0, 3.0, 30.0]), "platform": np.array(["ios", "tv", "kiosk"])}
            )
        ),
        "spec_empty": attempt(
            lambda: DesignSpec.fit({}, []).transform({"spend": np.array([1.0, 2.0])})
        ),
        "spec_empty_no_columns": attempt(lambda: DesignSpec.fit({}, []).transform({})),
        "spec_one_row": attempt(
            lambda: DesignSpec.fit({"spend": np.array([1.0])}, [Covariate(name="spend")])
        ),
        "spec_ragged": attempt(
            lambda: spec.transform({"spend": np.array([0.0, 3.0]), "platform": np.array(["ios"])})
        ),
        "core_operations": attempt(
            lambda: {
                name: getattr(operations, name) is function
                for name, function in (
                    ("estimate_cate", estimate_cate),
                    ("validate_cate", validate_cate),
                    ("targeting_rule", targeting_rule),
                    ("select_targeting_rule", select_targeting_rule),
                )
            }
        ),
    }


@call(
    "directed.clustered_cost",
    "cost_per_treated with clusters: typical, larger than any effect, at the float maximum, not finite",
)
def _directed_clustered_cost() -> Any:
    pair = stores()
    return sweep(
        "cost_per_treated",
        (0.5, 50.0, 1e308, math.inf, math.nan),
        lambda cost: selected(pair, cost_per_treated=cost, bootstrap=BOOT),
    )


@call(
    "directed.held_out_overflow",
    "outcomes near overflow in the held-out half only: the fit succeeds and held-out numbers are not finite",
)
def _directed_held_out_overflow() -> Any:
    out = {}
    for scale in (1e150, 1e200, 1e300, 1e306):
        clustered = with_columns(
            STORES,
            revenue=lambda i: (
                STORES["revenue"][i] * (scale if honest_half(STORES["store_id"][i]) else 1.0)
            ),
        )
        observed = with_columns(
            STORE_ROLLOUT,
            revenue=lambda i: (
                STORE_ROLLOUT["revenue"][i]
                * (scale if honest_half(STORE_ROLLOUT["store_id"][i]) else 1.0)
            ),
        )
        plain = with_columns(
            PLAIN,
            revenue=lambda i: (
                PLAIN["revenue"][i] * (scale if honest_half(PLAIN["user_id"][i]) else 1.0)
            ),
        )
        out[f"x{scale:g}.stores"] = {
            "validate": attempt(
                lambda: validate_cate(
                    *stores(clustered), "revenue", interact=["spend"], bootstrap=BOOT
                )
            ),
            "rule": read_rule(
                lambda: targeting_rule(
                    *stores(clustered), "revenue", interact=["spend"], fraction=0.4, bootstrap=BOOT
                ),
                cols=None,
            ),
        }
        out[f"x{scale:g}.store_rollout"] = {
            "validate": attempt(
                lambda: validate_cate(
                    *rollout(columns=observed, cluster="store_id"),
                    "revenue",
                    interact=["spend"],
                    bootstrap=BOOT,
                )
            ),
            "rule": read_rule(
                lambda: targeting_rule(
                    *rollout(columns=observed, cluster="store_id"),
                    "revenue",
                    interact=["spend"],
                    fraction=0.4,
                    bootstrap=BOOT,
                ),
                cols=None,
            ),
        }
        out[f"x{scale:g}.plain"] = {
            "validate": attempt(lambda: validate_cate(*bind(plain), "revenue", interact=["spend"])),
            "rule": read_rule(
                lambda: targeting_rule(*bind(plain), "revenue", interact=["spend"], fraction=0.4),
                cols=None,
            ),
        }
    return out


def placed_stores(
    fitted: int, held: int, members: int = 20, **options: Any
) -> dict[str, list[Any]]:
    """A cohort whose store names put ``fitted`` stores in the fitting half of the default
    split and ``held`` in the held-out half. Arms alternate within each store, unless
    ``confounding`` is given: then each unit's arm is drawn from the cohort's propensity."""
    names = [f"s{index:03d}" for index in range(400)]
    chosen = [n for n in names if not honest_half(n)][:fitted]
    chosen += [n for n in names if honest_half(n)][:held]
    columns = cohort(len(chosen) * members, **options)
    columns["store_id"] = [chosen[row // members] for row in range(len(chosen) * members)]
    return columns


@call(
    "directed.one_held_out_store",
    "an observational holdout of one to three mixed-arm stores: no cluster variance, no resampling",
)
def _directed_one_held_out_store() -> Any:
    out = {}
    for held in (1, 2, 3):
        columns = placed_stores(6, held, confounding=0.8)
        out[f"held={held}"] = {
            "validate": attempt(
                lambda: validate_cate(
                    *rollout(columns=columns, cluster="store_id"),
                    "revenue",
                    interact=["spend"],
                    bootstrap=BOOT,
                )
            ),
            "rule": read_rule(
                lambda: targeting_rule(
                    *rollout(columns=columns, cluster="store_id"),
                    "revenue",
                    interact=["spend"],
                    fraction=0.4,
                    bootstrap=BOOT,
                ),
                cols=None,
            ),
            "rule_cluster_grain": read_rule(
                lambda: targeting_rule(
                    *rollout(columns=columns, cluster="store_id", intervention_grain="cluster"),
                    "revenue",
                    interact=["spend"],
                    fraction=0.4,
                    bootstrap=BOOT,
                ),
                cols=None,
            ),
        }
    return out


@call(
    "directed.mixed_arm_clusters_arrays",
    "array functions with clusters that mix arms under the randomized score: draws that lose an arm",
)
def _directed_mixed_arm_clusters_arrays() -> Any:
    out = {}
    for name, held, treated_stores in (
        ("two_treated_stores", 8, 2),
        ("three_treated_stores", 8, 3),
        ("all_mixed", 6, 6),
    ):
        columns = placed_stores(8, held, members=12, slope=3.0)
        held_names = sorted({s for s in columns["store_id"] if honest_half(s)})
        mixed = set(held_names[:treated_stores])
        columns["variant"] = [
            v if (not honest_half(s) or s in mixed) else C
            for v, s in zip(columns["variant"], columns["store_id"], strict=True)
        ]
        a = arrays(columns)
        boot = {"clustered": True, "bootstrap_seed": 7, "bootstrap_repetitions": 199}
        out[name] = {
            "validate": attempt(lambda: array_call(validate_cate_arrays, a, **boot)),
            "rule": read_rule(
                lambda: array_call(targeting_rule_arrays, a, fraction=0.4, **boot), cols=None
            ),
            "rule_cluster_deploy": read_rule(
                lambda: array_call(
                    targeting_rule_arrays, a, fraction=0.4, deploy_grain="cluster", **boot
                ),
                cols=None,
            ),
            "select": read_selection(
                lambda: array_call(
                    select_targeting_rule_arrays, a, fractions=(0.2, 0.4), seed=3, n_folds=2, **boot
                ),
                cols=None,
            ),
        }
    return out


@call(
    "directed.thin_folds_score_summary",
    "clustered selection with the randomized score summarised as scores: folds holding one store of an arm",
)
def _directed_thin_folds_score_summary() -> Any:
    out = {}
    for k, folds in ((16, 2), (24, 3), (24, 5), (40, 5)):
        a = arrays(cohort(12 * k, 5, clusters=k, slope=3.0, between=0.5))
        for summary in ("score", "welch"):
            out[f"stores={k}.folds={folds}.{summary}"] = read_selection(
                lambda: array_call(
                    select_targeting_rule_arrays,
                    a,
                    fractions=(0.2, 0.4),
                    seed=3,
                    n_folds=folds,
                    clustered=True,
                    arm_summary=summary,
                    bootstrap_seed=7,
                    bootstrap_repetitions=99,
                ),
                cols=None,
            )
    return out


@call(
    "directed.family_tails",
    "clustered alpha against family size: the tail each group and CLAN row is allowed",
)
def _directed_family_tails() -> Any:
    experiment, reader = stores()
    out = {}
    for alpha in (0.3, 0.1, 0.07, 0.05):
        for n_groups in (2, 3, 6, 7):
            out[f"alpha={alpha}.n_groups={n_groups}"] = attempt(
                lambda: validate_cate(
                    experiment,
                    reader,
                    "revenue",
                    interact=["spend", "tenure", PLATFORM],
                    n_groups=n_groups,
                    alpha=alpha,
                    bootstrap=BOOT,
                )
            )
    return out


@call(
    "directed.float_maximum_arrays",
    "array functions with held-out outcomes at the float maximum: same sign, opposite signs by arm, both summaries",
)
def _directed_float_maximum_arrays() -> Any:
    out = {}
    for name, columns, clustered in (("stores", STORES, True), ("plain", PLAIN, False)):
        a = arrays(columns)
        key = a["cluster_ids"] if clustered else a["unit_ids"]
        held = np.array([honest_half(identity) for identity in key])
        peak = float(np.abs(a["y"][held]).max())
        for scale_name, top in (("max", 1.7e308), ("half_max", 8e307), ("tenth_max", 1.7e307)):
            same = np.where(held, a["y"] * (top / peak), a["y"])
            opposite = np.where(held & (a["d"] == 0.0), -same, same)
            for sign_name, y in (("same_sign", same), ("opposite_signs", opposite)):
                for summary in ("welch", "score"):
                    options: dict[str, Any] = {"y": y, "arm_summary": summary}
                    if clustered:
                        options |= {
                            "clustered": True,
                            "bootstrap_seed": 7,
                            "bootstrap_repetitions": 99,
                        }
                    out[f"{name}.{scale_name}.{sign_name}.{summary}"] = {
                        "validate": attempt(lambda: array_call(validate_cate_arrays, a, **options)),
                        "rule": attempt(
                            lambda: array_call(targeting_rule_arrays, a, fraction=0.4, **options)
                        ),
                    }
    return out


@call(
    "directed.overflow_boundary",
    "outcomes scaled to where squares overflow (1e152 to 1e156): which numbers survive, unclustered and clustered",
)
def _directed_overflow_boundary() -> Any:
    out = {}
    for scale in (1e152, 1e153, 1e154, 1e155, 1e156):
        plain = with_columns(SAME, revenue=lambda i: SAME["revenue"][i] * scale)
        clustered = with_columns(STORES, revenue=lambda i: STORES["revenue"][i] * scale)
        observed = with_columns(
            STORE_ROLLOUT, revenue=lambda i: STORE_ROLLOUT["revenue"][i] * scale
        )
        out[f"x{scale:g}.plain"] = four(lambda: bind(plain), cols=None)
        out[f"x{scale:g}.stores"] = four(lambda: stores(clustered), bootstrap=BOOT, cols=None)
        out[f"x{scale:g}.stores_ard"] = read_fit(
            lambda: estimate_cate(*stores(clustered), "revenue", interact=["spend"], ard=True),
            cols=None,
        )
        out[f"x{scale:g}.store_rollout"] = four(
            lambda: rollout(columns=observed, cluster="store_id"), bootstrap=BOOT, cols=None
        )
    return out


@call(
    "directed.tied_scores_observational",
    "a categorical-only score under an observational clustered design: groups that a resample leaves empty",
)
def _directed_tied_scores_observational() -> Any:
    out = {}
    for n_groups in (2, 3, 5):
        out[f"n_groups={n_groups}"] = attempt(
            lambda: validate_cate(
                *rollout(columns=STORE_ROLLOUT, cluster="store_id"),
                "revenue",
                interact=[PLATFORM],
                n_groups=n_groups,
                bootstrap=BOOT,
            )
        )
    out["rule"] = read_rule(
        lambda: targeting_rule(
            *rollout(columns=STORE_ROLLOUT, cluster="store_id"),
            "revenue",
            interact=[PLATFORM],
            fraction=0.4,
            bootstrap=BOOT,
        ),
        cols=None,
    )
    out["select"] = read_selection(
        lambda: select_targeting_rule(
            *rollout(columns=STORE_ROLLOUT, cluster="store_id"),
            "revenue",
            interact=[PLATFORM],
            fractions=(0.2, 0.4, 0.6),
            seed=3,
            bootstrap=BOOT,
        ),
        cols=None,
    )
    return out


@call(
    "directed.custom_score_extremes",
    "a caller-supplied clustered score of alternating values at the float maximum: resamples that are not finite",
)
def _directed_custom_score_extremes() -> Any:
    a = arrays(STORES)

    def extreme(size: float) -> Callable[..., Any]:
        def psi_fn(y: Any, d: Any, X: Any, unit_ids: Any, cluster_ids: Any) -> Any:
            sign = np.array([1.0 if int(unit[1:]) % 2 else -1.0 for unit in unit_ids])
            return size * sign * (1.0 + 0.001 * d), np.ones(y.shape, dtype=bool)

        return psi_fn

    out = {}
    for size in (1.0, 1e300, 8e307, 1.7e308):
        options = {
            "psi_fn": extreme(size),
            "arm_summary": "score",
            "clustered": True,
            "bootstrap_seed": 7,
            "bootstrap_repetitions": 99,
        }
        out[f"size={size:g}"] = {
            "validate": attempt(lambda: array_call(validate_cate_arrays, a, **options)),
            "rule": attempt(lambda: array_call(targeting_rule_arrays, a, fraction=0.4, **options)),
            "select": attempt(
                lambda: array_call(
                    select_targeting_rule_arrays, a, fractions=(0.2, 0.4, 0.6), seed=3, **options
                )
            ),
        }
    return out


# Second sightings and both sides of each threshold: what one earlier call alone would guard.


@call(
    "directed.advisory_context",
    "what the unseen-level advisory names: covariate, level, rows and fits, by route and by score",
)
def _directed_advisory_context() -> Any:
    def told(thunk: Callable[[], Any]) -> Any:
        """The code and context of every coded warning a call gives, in the order given."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outcome = attempt(lambda: type(thunk()).__name__)
        coded = [w.message for w in caught if getattr(w.message, "code", None)]
        return {
            "outcome": outcome,
            "warnings": [{"code": w.code, "context": norm(dict(w.context))} for w in coded],
        }

    plain = unseen_columns()
    held_store = next(s for s in STORE_ROLLOUT["store_id"] if honest_half(s))
    first = STORE_ROLLOUT["store_id"].index(held_store)
    clustered = with_columns(
        STORE_ROLLOUT, platform=lambda i: "kiosk" if i == first else STORE_ROLLOUT["platform"][i]
    )
    a = arrays(plain)
    options = {"interact": ["spend"]}
    grid = {"fractions": (0.2, 0.4), "seed": 3}
    return {
        "validate": told(lambda: validate_cate(*rollout(columns=plain), "revenue", **options)),
        "rule": told(
            lambda: targeting_rule(*rollout(columns=plain), "revenue", fraction=0.4, **options)
        ),
        "select": told(
            lambda: select_targeting_rule(*rollout(columns=plain), "revenue", **grid, **options)
        ),
        "clustered_validate": told(
            lambda: validate_cate(
                *rollout(columns=clustered, cluster="store_id"),
                "revenue",
                bootstrap=BOOT,
                **options,
            )
        ),
        "clustered_select": told(
            lambda: select_targeting_rule(
                *rollout(columns=clustered, cluster="store_id"),
                "revenue",
                bootstrap=BOOT,
                **grid,
                **options,
            )
        ),
        "custom_score": told(
            lambda: array_call(
                validate_cate_arrays,
                a,
                adjustment=("spend", "platform"),
                psi_fn=recording_psi([]),
                arm_summary="score",
            )
        ),
        "no_unseen_level": told(lambda: validate_cate(*rollout(), "revenue", **options)),
    }


@call(
    "directed.thresholds",
    "each side of a threshold: leverage, collinearity, units per one-hot level, units per half",
)
def _directed_thresholds() -> Any:
    def level_on(rows: Sequence[int]) -> dict[str, Any]:
        return with_columns(
            PLAIN, platform=lambda i: "kiosk" if i in rows else PLAIN["platform"][i]
        )

    def halves(held_treated: int) -> dict[str, list[Any]]:
        """Units whose held-out half has two controls and this many treated."""
        held = [i for i, unit in enumerate(PLAIN["user_id"]) if honest_half(unit)]
        fitted = [i for i, unit in enumerate(PLAIN["user_id"]) if not honest_half(unit)][:60]
        control = [i for i in held if PLAIN["variant"][i] == C][:2]
        treated = [i for i in held if PLAIN["variant"][i] == T][:held_treated]
        rows = sorted(fitted + control + treated)
        return {name: [values[i] for i in rows] for name, values in PLAIN.items()}

    out: dict[str, Any] = {}
    for size in (1e3, 1e4, 1e5, 1e6, 1e7):
        outlier = with_columns(PLAIN, spend=lambda i: size if i == 11 else PLAIN["spend"][i])
        out[f"outlier={size:g}"] = fitted(outlier)
    for wobble in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        near = with_columns(
            PLAIN, spend_copy=lambda i: PLAIN["spend"][i] + wobble * PLAIN["tenure"][i]
        )
        out[f"near_copy={wobble:g}"] = fitted(near, interact=("spend",), adjust=("spend_copy",))
    for name, rows in (
        ("one_and_two", (10, 11, 13)),
        ("two_and_two", (10, 11, 12, 13)),
        ("three_and_two", (10, 11, 12, 13, 14)),
    ):
        out[f"interacted_level.{name}"] = fitted(level_on(rows), interact=(PLATFORM,))
    for rows in ((11,), (11, 13)):
        out[f"adjusted_level.{len(rows)}"] = fitted(level_on(rows), adjust=(PLATFORM,))
    for held_treated in (1, 2, 3):
        out[f"held_treated={held_treated}"] = refusals_of(lambda: bind(halves(held_treated)))
    return out


@call(
    "directed.refusals_again",
    "refusals one other call sees, on another cohort, metric kind or clustering",
)
def _directed_refusals_again() -> Any:
    three = cohort(300, 7, clusters=30, arms=(C, T, "treatment_b"))
    ratio = MetricSpec(name="aov", type="ratio", numerator="revenue", denominator="orders")
    converted = {"metrics": (CONVERTED,)}
    clustered = {"cluster": "store_id"}
    a = arrays(SAME_STORES)
    n = a["y"].size
    boot = {"clustered": True, "bootstrap_seed": 7, "bootstrap_repetitions": 50}
    fit = estimate_cate(*stores(SAME_STORES), "revenue", interact=["spend"])
    rule = targeting_rule(
        *stores(SAME_STORES, grain="unit"),
        "revenue",
        interact=["spend"],
        fraction=0.4,
        bootstrap=BOOT,
    )
    spend = {"spend": NEW["spend"]}
    repeated = a["unit_ids"].copy()
    repeated[-1] = repeated[0]
    array_cases: dict[str, dict[str, Any]] = {
        "y_two_dimensional": {"y": a["y"].reshape(2, -1)},
        "d_long": {"d": np.append(a["d"], 1.0)},
        "d_negative": {"d": np.where(a["d"] == 1.0, 1.0, -1.0)},
        "y_infinite": {"y": np.append(a["y"][:-1], np.inf)},
        "unit_ids_long": {"unit_ids": np.append(a["unit_ids"], "extra")},
        "unit_ids_float": {"unit_ids": np.arange(n, dtype=float)},
        "unit_ids_duplicate": {"unit_ids": repeated},
        "cluster_ids_long": {"cluster_ids": np.append(a["cluster_ids"], "extra")},
        "cluster_ids_boolean": {"cluster_ids": a["d"] == 1.0},
        "covariate_rows": {"cols": {**a["cols"], "spend": a["cols"]["spend"][:-2]}},
    }
    out: dict[str, Any] = {
        "three_arms": refusals_of(lambda: stores(three, **converted), "converted"),
        "ratio": refusals_of(lambda: stores(SAME_STORES, metrics=(ratio,)), "aov"),
        "adjustment_is_outcome": refusals_of(
            lambda: rollout("spend", "converted", columns=STORE_ROLLOUT, **clustered, **converted),
            "converted",
        ),
        "max_smd": refusals_of(
            lambda: rollout(columns=STORE_ROLLOUT, max_smd=0.2, **clustered, **converted),
            "converted",
        ),
        "missing_policy": refusals_of(
            lambda: rollout(columns=STORE_ROLLOUT, missing="allow", **clustered)
        ),
        "declared_both": refusals_of(
            lambda: stores(SAME_STORES), interact=("region",), adjust=(REGION,), bootstrap=BOOT
        ),
        "declared_knots": refusals_of(
            lambda: rollout(columns=SAME_ROLLOUT),
            interact=(Covariate(name="spend", knots=(9.0,)),),
            adjust=(Covariate(name="spend", knots=1),),
        ),
        "single_level": refusals_of(
            lambda: stores(with_columns(SAME_STORES, region=["na"] * n)), interact=(REGION,)
        ),
        "rank_deficient": refusals_of(
            lambda: stores(
                with_columns(SAME_STORES, twice=lambda i: 2.0 * SAME_STORES["tenure"][i] + 1.0)
            ),
            interact=("tenure",),
            adjust=("twice",),
            bootstrap=BOOT,
        ),
        "singular_wald": refusals_of(
            lambda: stores(cohort(300, 9, clusters=6)),
            interact=("spend", "tenure", PLATFORM, REGION),
            bootstrap=BOOT,
        ),
        "each_arm_needs": refusals_of(
            lambda: bind(with_columns(SAME, variant=lambda i: C if i == 9 else T), **converted),
            "converted",
        ),
        "fraction_too_small": attempt(
            lambda: targeting_rule(
                *bind(PLAIN, **converted), "converted", interact=["spend"], fraction=0.005
            )
        ),
        "grid_empty": selected(stores(SAME_STORES), fractions=[], bootstrap=BOOT),
        "grid_repeated": selected(stores(SAME_STORES), fractions=(1.0, 1), bootstrap=BOOT),
        "grid_outside": selected(stores(SAME_STORES), fractions=(0.5, 2.0), bootstrap=BOOT),
        "contrast_missing_covariate": attempt(lambda: fit.contrast({"spend": 1.0}, {})),
        "score_ids_shape": attempt(lambda: fit.score(spend, cluster_ids=np.array(["n1"]))),
        "predict_grain_mismatch": attempt(
            lambda: rule.predict(spend, cluster_ids=NEW_STORES, deploy_grain="cluster")
        ),
        "partial_cluster": refusals_of(
            lambda: rollout(
                columns=STORE_ROLLOUT,
                overlap="trim",
                min_propensity=0.25,
                intervention_grain="cluster",
                **clustered,
            ),
            bootstrap=BOOT,
        ),
        "score_not_finite": attempt(
            lambda: edited(
                TargetingRule,
                rule.model_dump_json(),
                ("score_state", "coefficients", 0),
                1e308,
            ).predict({"spend": np.array([1e6])})
        ),
    }
    for name, changes in array_cases.items():
        out[f"arrays.{name}"] = {
            "fit": "not asked"
            if "unit_ids" in changes
            else attempt(lambda: array_call(fit_cate, a, **{"clustered": True, **changes})),
            "validate": attempt(lambda: array_call(validate_cate_arrays, a, **boot, **changes)),
        }
    return out


@call(
    "directed.weighted_cut_boundary",
    "a unit policy on clustered rows: fractions that end on a held-out unit, within rounding of it, and beyond",
)
def _directed_weighted_cut_boundary() -> Any:
    # 320 units are held out, so a share of 238/320 = 0.74375 ends exactly on a unit. The cut
    # treats a share within its rounding allowance of that as the same; the allowance ends
    # between the third and the fifth value, and the fourth lies on it.
    experiment, reader = stores(grain="unit")
    return sweep(
        "fraction",
        (
            0.7438,
            0.74375,
            0.7437499999999269,
            0.7437499999999267,
            0.7437499999999266,
            0.7437,
        ),
        lambda fraction: read_rule(
            lambda: targeting_rule(
                experiment, reader, "revenue", interact=["spend"], fraction=fraction, bootstrap=BOOT
            ),
            cols=None,
        ),
    )


@call(
    "directed.generators",
    "interact as a fresh generator for each of the four operations, and fractions as one",
)
def _directed_generators() -> Any:
    experiment, reader = bind(PLAIN)
    given = (experiment, reader, "revenue")
    return {
        "estimate": read_fit(lambda: estimate_cate(*given, interact=iter(["spend"]))),
        "validate": attempt(lambda: validate_cate(*given, interact=iter(["spend"]))),
        "rule": read_rule(lambda: targeting_rule(*given, interact=iter(["spend"]), fraction=0.4)),
        "select": read_selection(
            lambda: select_targeting_rule(
                *given, interact=iter(["spend"]), fractions=(0.2, 0.4), seed=3
            )
        ),
        "fractions_generator": read_selection(
            lambda: select_targeting_rule(
                *given, interact=["spend"], fractions=(f for f in (0.2, 0.4)), seed=3
            )
        ),
    }


@call(
    "directed.rule_generations",
    "a reloaded rule compared with the object it was saved from, three times over",
)
def _directed_rule_generations() -> Any:
    rule = targeting_rule(*bind(PLAIN), "revenue", interact=["spend", PLATFORM], fraction=0.4)
    out: dict[str, Any] = {}
    for generation in (1, 2, 3):
        previous, rule = rule, TargetingRule.model_validate_json(rule.model_dump_json())
        out[f"{generation}_equals_previous"] = rule == previous
        out[f"{generation}_same_json"] = rule.model_dump_json() == previous.model_dump_json()
    return out


@call(
    "directed.arm_as_covariate",
    "a covariate that copies the arm: nothing varies, and the gate reads rounding noise",
)
def _directed_arm_as_covariate() -> Any:
    copied = with_columns(PLAIN, seen=[float(v == T) for v in PLAIN["variant"]])
    apart = with_columns(PLAIN, seen=[3.0 + 0.1 * (v == T) for v in PLAIN["variant"]])
    return {
        name: attempt(lambda: validate_cate(*bind(columns), "revenue", interact=["seen"]))
        for name, columns in (("zero_one", copied), ("shifted", apart))
    }


@call(
    "directed.tied_store_means",
    "whole clusters of different size whose members have the same mix of predictions",
)
def _directed_tied_store_means() -> Any:
    rule = targeting_rule(*stores(), "revenue", interact=[PLATFORM], fraction=0.5, bootstrap=BOOT)
    mixes = {"a": 1, "b": 3, "c": 7, "d": 2, "e": 11, "f": 5}
    platform = [p for size in mixes.values() for p in ("ios", "web", "web", "android") * size]
    ids = [name for name, size in mixes.items() for _ in range(4 * size)]
    cols = {"platform": np.array(platform, dtype=object)}
    return {
        "rule": norm(rule),
        "predict": rule.predict(cols, cluster_ids=np.array(ids, object)),
    }


@call(
    "directed.policy_without_an_arm",
    "a unit policy on clustered rows whose few treated units are all in one arm",
)
def _directed_policy_without_an_arm() -> Any:
    experiment, reader = stores(grain="unit")
    return sweep(
        "fraction",
        (0.002, 0.004, 0.007, 0.01),
        lambda fraction: read_rule(
            lambda: targeting_rule(
                experiment,
                reader,
                "revenue",
                interact=["spend"],
                fraction=fraction,
                bootstrap=BOOT,
            ),
            cols=None,
        ),
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
