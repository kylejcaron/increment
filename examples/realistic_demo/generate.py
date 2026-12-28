"""Synthetic, realistic, NORMALIZED analytics warehouse generator.

Writes a small Hive-partitioned Parquet warehouse (dimension tables, an SCD2
plan-history snapshot, fact tables, and a behavioral event stream) simulating
two A/B tests on disjoint user cohorts: a checkout redesign
(``experiment_id = "checkout_redesign"``) and one-tap express pay at checkout
(``experiment_id = "express_checkout"``), whose users are assigned on their
first visit and triggered only if they later reach checkout.
The warehouse is meant to be analyzed by ``increment``'s semantic layer via
YAML fact-source definitions bound to the exact table/column names below;
do not rename them without a very good reason.

Layout::

    warehouse/
      dim_user/part=00000/users.parquet
      snap_user_plan/part=00000/plans.parquet
      fact_assignment/part=00000/assignments.parquet
      fact_exposure/part=00000/exposures.parquet
      fact_orders/part=00000/orders.parquet
      events/part=00000/events.parquet

Partition ``p`` owns the disjoint ``user_id`` ranges ``[p*U+1, (p+1)*U]``
(checkout_redesign's cohort) and the same range shifted by
``_EXPRESS_USER_ID_OFFSET`` (express_checkout's cohort); every table's
partition-``p`` file holds only those users, so referential integrity is
partition-local.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Experiment geometry and effect-size constants, shared across partitions so
# pooled results remain stable.
# ---------------------------------------------------------------------------

EXPERIMENT_ID = "checkout_redesign"
CONTROL_VARIANT = "control"
TREATMENT_VARIANT = "treatment"

#: Experiment window. Plan upgrades occur strictly after ``_END``.
_START = np.datetime64("2025-01-15T00:00:00", "us")
_EXPERIMENT_DURATION_DAYS = 30
_END = _START + np.timedelta64(_EXPERIMENT_DURATION_DAYS, "D")

_ASSIGNMENT_WINDOW_DAYS = 5.0
_EXPOSURE_LAG_DAYS = 2.0  # trigger lands 0..2 days after assignment
_TRIGGER_RATE = 0.60  # arm-independent (counterfactual triggering)

_CONVERSION_WINDOW_DAYS = 14.0
_CONTROL_PURCHASE_RATE = 0.25
_TREATMENT_PURCHASE_RATE = 0.30
_SECOND_ORDER_RATE = 0.25
_SECOND_ORDER_LAG_DAYS = 6.0  # 0..6 days after the first order
_ORDER_REFUND_RATE = 0.08
_ORDER_CURRENCY = "USD"

# Order value = user spend level (mean-one lognormal) x per-order Gamma draw.
# Per-order CV^2 = exp(sigma_user^2) * (1 + 1/shape) - 1, about 1.0 here:
# right-skewed baskets that vary order to order and between users.
_ORDER_VALUE_MEAN = 71.25
_ORDER_VALUE_SHAPE = 1.5
_USER_SPEND_SIGMA = 0.47

_RETENTION_RATE = 0.65  # arm-independent guardrail
_RETENTION_WINDOW_LOW_DAYS = 7.0
_RETENTION_WINDOW_HIGH_DAYS = 14.0  # exclusive

_RUM_LAG_DAYS = 2.0  # post-exposure page_load lands within 2 days
_RUM_LOAD_TIME_MEAN_MS = 750.0
_RUM_LOAD_TIME_SD_MS = 120.0

_PRE_HISTORY_LOW_DAYS = 2.0
_PRE_HISTORY_HIGH_DAYS = 60.0
_PRE_PAGE_LOAD_MEAN_MS = 700.0
_PRE_PAGE_LOAD_SD_MS = 150.0

_PLAN_UPGRADE_RATE = 0.30
_PLAN_UPGRADE_LAG_DAYS_LOW = 1.0  # after _END
_PLAN_UPGRADE_LAG_DAYS_HIGH = 45.0
_SIGNUP_LOOKBACK_DAYS_LOW = 30
_SIGNUP_LOOKBACK_DAYS_HIGH = 400

#: express_checkout: assigned on the first visit, triggered on reaching
#: checkout. Its cohort is checkout_redesign's ids shifted by the offset below,
#: drawn from its own random stream, so checkout_redesign's rows never change.
EXPRESS_EXPERIMENT_ID = "express_checkout"
_EXPRESS_USER_ID_OFFSET = 1_000_000_000
_EXPRESS_STREAM = 1
_EXPRESS_START = _START + np.timedelta64(5, "D")
_EXPRESS_TRIGGER_RATE = 0.40  # arm-independent (counterfactual triggering)
_EXPRESS_CONTROL_PURCHASE_RATE = 0.25
_EXPRESS_TREATMENT_PURCHASE_RATE = 0.34
#: One-click "buy now" orders skip the checkout page, so the treatment never
#: reaches them: untriggered users buy at this rate in both arms, diluting
#: the effect among all assigned users.
_EXPRESS_DIRECT_PURCHASE_RATE = 0.10

#: Tail traffic extends beyond every metric window, keeping freshness checks
#: meaningful for each event type and for ``fact_orders``.
_TAIL_USERS_PER_PARTITION = 200
_TAIL_OFFSET_DAYS = 40.0


_SENTINEL_VALID_TO = np.datetime64("9999-12-31T00:00:00", "us")

_US_PER_DAY = 86_400_000_000

_COUNTRIES = np.array(["US", "GB", "DE"])
_COUNTRY_WEIGHTS = np.array([0.6, 0.2, 0.2])
_CHANNELS = np.array(["organic", "paid", "referral"])
_CHANNEL_WEIGHTS = np.array([0.5, 0.3, 0.2])
_DEVICES = np.array(["ios", "android", "web"])
_DEVICE_WEIGHTS = np.array([0.45, 0.35, 0.20])
_PAGES = np.array(["/home", "/checkout"])
_PAGE_WEIGHTS = np.array([0.7, 0.3])
_REFERRERS = np.array(["google", "direct", "newsletter", "twitter", ""])


# ---------------------------------------------------------------------------
# Small numpy helpers
# ---------------------------------------------------------------------------


def _days_to_td64us(days: np.ndarray) -> np.ndarray:
    """Fractional-day offsets (float array) -> timedelta64[us] array."""
    return (
        (np.asarray(days, dtype=np.float64) * _US_PER_DAY)
        .astype(np.int64)
        .astype("timedelta64[us]")
    )


def _running_index(counts: np.ndarray) -> np.ndarray:
    """0, 1, 2, ... within each unit's run of ``np.repeat(units, counts)``."""
    counts = np.asarray(counts)
    return np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)


def _session_ids(rng: np.random.Generator, n: int, prefix: str) -> np.ndarray:
    raw = rng.integers(0, 2**40, size=n, dtype=np.int64)
    return np.array([f"{prefix}_{v:010x}" for v in raw])


def _assign_variant(rng: np.random.Generator, user_ids: np.ndarray) -> np.ndarray:
    """Draw independent arm assignments with constant 50/50 probability."""
    is_treatment = rng.random(len(user_ids)) < 0.5
    return np.where(is_treatment, TREATMENT_VARIANT, CONTROL_VARIANT)


def _weighted_choice(
    rng: np.random.Generator, values: np.ndarray, weights: np.ndarray, size: int
) -> np.ndarray:
    return rng.choice(values, size=size, p=weights)


# ---------------------------------------------------------------------------
# Dimension tables
# ---------------------------------------------------------------------------


def _gen_dim_user(rng: np.random.Generator, user_ids: np.ndarray) -> dict:
    n = len(user_ids)
    lookback_days = rng.integers(_SIGNUP_LOOKBACK_DAYS_LOW, _SIGNUP_LOOKBACK_DAYS_HIGH, size=n)
    signup_date = _START.astype("datetime64[D]") - lookback_days.astype("timedelta64[D]")
    return {
        "user_id": user_ids,
        "signup_date": signup_date,
        "country": _weighted_choice(rng, _COUNTRIES, _COUNTRY_WEIGHTS, n),
        "acquisition_channel": _weighted_choice(rng, _CHANNELS, _CHANNEL_WEIGHTS, n),
    }


def _gen_snap_user_plan(
    rng: np.random.Generator, user_ids: np.ndarray, signup_date: np.ndarray
) -> dict:
    n = len(user_ids)
    valid_from = signup_date.astype("datetime64[us]")

    upgrade_mask = rng.random(n) < _PLAN_UPGRADE_RATE
    upgrade_lag = rng.uniform(_PLAN_UPGRADE_LAG_DAYS_LOW, _PLAN_UPGRADE_LAG_DAYS_HIGH, size=n)
    upgrade_at = _END + _days_to_td64us(upgrade_lag)

    free_valid_to = np.where(upgrade_mask, upgrade_at, _SENTINEL_VALID_TO).astype("datetime64[us]")

    free_rows = {
        "user_id": user_ids,
        "plan": np.full(n, "free"),
        "valid_from": valid_from,
        "valid_to": free_valid_to,
    }

    upgraded_ids = user_ids[upgrade_mask]
    n_up = len(upgraded_ids)
    pro_rows = {
        "user_id": upgraded_ids,
        "plan": np.full(n_up, "pro"),
        "valid_from": upgrade_at[upgrade_mask],
        "valid_to": np.full(n_up, _SENTINEL_VALID_TO, dtype="datetime64[us]"),
    }

    return {
        "user_id": np.concatenate([free_rows["user_id"], pro_rows["user_id"]]),
        "plan": np.concatenate([free_rows["plan"], pro_rows["plan"]]),
        "valid_from": np.concatenate([free_rows["valid_from"], pro_rows["valid_from"]]),
        "valid_to": np.concatenate([free_rows["valid_to"], pro_rows["valid_to"]]),
    }


# ---------------------------------------------------------------------------
# Fact tables
# ---------------------------------------------------------------------------


def _gen_fact_assignment(
    rng: np.random.Generator,
    user_ids: np.ndarray,
    *,
    experiment_id: str,
    start: np.datetime64,
) -> dict:
    n = len(user_ids)
    variant = _assign_variant(rng, user_ids)
    lag = rng.uniform(0.0, _ASSIGNMENT_WINDOW_DAYS, size=n)
    assigned_at = start + _days_to_td64us(lag)
    return {
        "user_id": user_ids,
        "experiment_id": np.full(n, experiment_id),
        "variant": variant,
        "assigned_at": assigned_at,
    }


def _gen_fact_exposure(
    rng: np.random.Generator,
    user_ids: np.ndarray,
    variant: np.ndarray,
    assigned_at: np.ndarray,
    *,
    experiment_id: str,
    trigger_rate: float,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (exposure_columns, triggered_user_ids, triggered_variant,
    triggered_base_exposed_at); the latter three feed orders/retention/RUM.
    """
    n = len(user_ids)
    triggered_mask = rng.random(n) < trigger_rate  # arm-independent
    t_user_ids = user_ids[triggered_mask]
    t_variant = variant[triggered_mask]
    t_assigned_at = assigned_at[triggered_mask]
    n_t = len(t_user_ids)

    trigger_lag = rng.uniform(0.0, _EXPOSURE_LAG_DAYS, size=n_t)
    base_exposed_at = t_assigned_at + _days_to_td64us(trigger_lag)

    counts = rng.integers(1, 4, size=n_t)  # 1..3 exposure rows per triggered user
    idx = _running_index(counts)
    row_user_ids = np.repeat(t_user_ids, counts)
    row_variant = np.repeat(t_variant, counts)
    row_base = np.repeat(base_exposed_at, counts)
    jitter = idx * 0.02 + rng.uniform(0.0, 0.01, size=len(idx))
    exposed_at = row_base + _days_to_td64us(jitter)

    columns = {
        "user_id": row_user_ids,
        "experiment_id": np.full(len(row_user_ids), experiment_id),
        "variant": row_variant,
        "exposed_at": exposed_at,
        "surface": np.full(len(row_user_ids), "checkout"),
    }
    return columns, t_user_ids, t_variant, base_exposed_at


def _order_amounts(rng: np.random.Generator, spend_level: np.ndarray) -> np.ndarray:
    """One independent, right-skewed order value per entry of ``spend_level``."""
    scale = spend_level * _ORDER_VALUE_MEAN / _ORDER_VALUE_SHAPE
    return np.round(rng.gamma(_ORDER_VALUE_SHAPE, scale), 2)


def _gen_fact_orders(
    rng: np.random.Generator,
    user_ids: np.ndarray,
    variant: np.ndarray,
    anchor_at: np.ndarray,
    *,
    control_rate: float,
    treatment_rate: float,
) -> dict:
    """Orders from each user buying at its arm's rate, first within the
    conversion window after ``anchor_at``, sometimes followed by a second."""
    n_t = len(user_ids)
    purchase_rate = np.where(variant == TREATMENT_VARIANT, treatment_rate, control_rate)
    buy_mask = rng.random(n_t) < purchase_rate
    buyer_ids = user_ids[buy_mask]
    buyer_base = anchor_at[buy_mask]
    n_buy = len(buyer_ids)

    first_lag = rng.uniform(0.0, _CONVERSION_WINDOW_DAYS, size=n_buy)
    first_at = buyer_base + _days_to_td64us(first_lag)

    second_mask = rng.random(n_buy) < _SECOND_ORDER_RATE
    second_lag = rng.uniform(0.1, _SECOND_ORDER_LAG_DAYS, size=n_buy)
    second_at = first_at + _days_to_td64us(second_lag)

    order_user_ids = np.concatenate([buyer_ids, buyer_ids[second_mask]])
    ordered_at = np.concatenate([first_at, second_at[second_mask]])
    n_orders = len(order_user_ids)

    spend_level = rng.lognormal(-0.5 * _USER_SPEND_SIGMA**2, _USER_SPEND_SIGMA, size=n_buy)
    order_spend_level = np.concatenate([spend_level, spend_level[second_mask]])
    item_count = rng.integers(1, 5, size=n_orders).astype(np.int32)
    total_amount = _order_amounts(rng, order_spend_level)
    status = np.where(rng.random(n_orders) < _ORDER_REFUND_RATE, "refunded", "completed")

    return {
        "user_id": order_user_ids,
        "ordered_at": ordered_at,
        "status": status,
        "currency": np.full(n_orders, _ORDER_CURRENCY),
        "item_count": item_count,
        "total_amount": total_amount,
    }


# ---------------------------------------------------------------------------
# Event stream
# ---------------------------------------------------------------------------


def _blank_load_time(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def _gen_events_pre(
    rng: np.random.Generator, user_ids: np.ndarray, signup_date: np.ndarray
) -> dict:
    """Every user has activity from BEFORE the experiment: 1-3 page_views
    plus exactly one page_load timing sample, both 2..60 days prior;
    but NEVER before the user's own signup_date (snap_user_plan.valid_from
    for their initial 'free' row equals signup_date, so an event dated
    before it would make that user's plan unresolvable; a pre_exposure
    property lookup that finds no row at all, landing in the null segment
    instead of 'free'). signup lookback is drawn independently from the
    pre-history lag (30..400 days vs. 2..60 days) and CAN be shorter than
    60 days, so this cap is required, not defensive.
    """
    n = len(user_ids)
    lookback_days = (
        (_START.astype("datetime64[D]") - signup_date.astype("datetime64[D]"))
        .astype("timedelta64[D]")
        .astype(np.float64)
    )
    # 1-day margin below the user's own signup so the event is strictly after
    # it even at datetime64[D]-vs-[us] boundary precision.
    max_lag = np.minimum(_PRE_HISTORY_HIGH_DAYS, lookback_days - 1.0)
    assert np.all(max_lag >= _PRE_HISTORY_LOW_DAYS), (
        "signup lookback too short relative to _PRE_HISTORY_LOW_DAYS; "
        "_SIGNUP_LOOKBACK_DAYS_LOW must stay well above _PRE_HISTORY_LOW_DAYS + 1"
    )

    pv_counts = rng.integers(1, 4, size=n)
    pv_user_ids = np.repeat(user_ids, pv_counts)
    pv_max_lag = np.repeat(max_lag, pv_counts)
    n_pv = len(pv_user_ids)
    pv_lag = _PRE_HISTORY_LOW_DAYS + rng.uniform(0.0, 1.0, size=n_pv) * (
        pv_max_lag - _PRE_HISTORY_LOW_DAYS
    )
    pv_ts = _START - _days_to_td64us(pv_lag)
    pv = {
        "user_id": pv_user_ids,
        "session_id": _session_ids(rng, n_pv, "pre"),
        "event_name": np.full(n_pv, "page_view"),
        "event_ts": pv_ts,
        "page": _weighted_choice(rng, _PAGES, _PAGE_WEIGHTS, n_pv),
        "referrer": rng.choice(_REFERRERS, size=n_pv),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n_pv),
        "load_time_ms": _blank_load_time(n_pv),
    }

    pl_lag = _PRE_HISTORY_LOW_DAYS + rng.uniform(0.0, 1.0, size=n) * (
        max_lag - _PRE_HISTORY_LOW_DAYS
    )
    pl_ts = _START - _days_to_td64us(pl_lag)
    pl = {
        "user_id": user_ids,
        "session_id": _session_ids(rng, n, "pre"),
        "event_name": np.full(n, "page_load"),
        "event_ts": pl_ts,
        "page": _weighted_choice(rng, _PAGES, _PAGE_WEIGHTS, n),
        "referrer": rng.choice(_REFERRERS, size=n),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n),
        "load_time_ms": np.clip(
            rng.normal(_PRE_PAGE_LOAD_MEAN_MS, _PRE_PAGE_LOAD_SD_MS, size=n), 50.0, None
        ),
    }

    return _concat_dicts([pv, pl])


def _gen_events_rum(
    rng: np.random.Generator, triggered_user_ids: np.ndarray, base_exposed_at: np.ndarray
) -> dict:
    """One or more post-exposure page loads (RUM) per triggered user, latency
    drawn from the SAME distribution regardless of arm; no guardrail regression."""
    n = len(triggered_user_ids)
    load_counts = rng.integers(1, 5, size=n)
    rum_user_ids = np.repeat(triggered_user_ids, load_counts)
    rum_exposed_at = np.repeat(base_exposed_at, load_counts)
    n_loads = len(rum_user_ids)
    lag = rng.uniform(0.05, _RUM_LAG_DAYS, size=n_loads)
    ts = rum_exposed_at + _days_to_td64us(lag)
    return {
        "user_id": rum_user_ids,
        "session_id": _session_ids(rng, n_loads, "rum"),
        "event_name": np.full(n_loads, "page_load"),
        "event_ts": ts,
        "page": np.full(n_loads, "/checkout"),
        "referrer": rng.choice(_REFERRERS, size=n_loads),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n_loads),
        "load_time_ms": np.clip(
            rng.normal(_RUM_LOAD_TIME_MEAN_MS, _RUM_LOAD_TIME_SD_MS, size=n_loads),
            50.0,
            None,
        ),
    }


def _gen_events_retention(
    rng: np.random.Generator, user_ids: np.ndarray, anchor_at: np.ndarray
) -> tuple[dict, np.ndarray]:
    """~65% of users return with a page_view in [7, 14) days after their
    anchor; arm-independent (the retention rate itself is not conditioned
    on variant here; only exposure was)."""
    n = len(user_ids)
    retained_mask = rng.random(n) < _RETENTION_RATE
    r_user_ids = user_ids[retained_mask]
    r_base = anchor_at[retained_mask]
    n_r = len(r_user_ids)
    lag = rng.uniform(_RETENTION_WINDOW_LOW_DAYS, _RETENTION_WINDOW_HIGH_DAYS, size=n_r)
    ts = r_base + _days_to_td64us(lag)
    columns = {
        "user_id": r_user_ids,
        "session_id": _session_ids(rng, n_r, "ret"),
        "event_name": np.full(n_r, "page_view"),
        "event_ts": ts,
        "page": _weighted_choice(rng, _PAGES, _PAGE_WEIGHTS, n_r),
        "referrer": rng.choice(_REFERRERS, size=n_r),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n_r),
        "load_time_ms": _blank_load_time(n_r),
    }
    return columns, retained_mask


def _gen_tail(rng: np.random.Generator, partition_user_ids: np.ndarray) -> tuple[dict, dict]:
    """Tail traffic: the first ~200 users in the partition get a page_view,
    a page_load, AND an order dated ~40 days after the experiment start;
    well past every metric's analysis window, so freshness checks on every
    distinct event_name (and on fact_orders) never trip."""
    tail_ids = partition_user_ids[: min(_TAIL_USERS_PER_PARTITION, len(partition_user_ids))]
    n = len(tail_ids)
    jitter = rng.uniform(0.0, 1.0, size=n)
    tail_ts = _START + _days_to_td64us(_TAIL_OFFSET_DAYS + jitter)

    pv = {
        "user_id": tail_ids,
        "session_id": _session_ids(rng, n, "tail"),
        "event_name": np.full(n, "page_view"),
        "event_ts": tail_ts,
        "page": _weighted_choice(rng, _PAGES, _PAGE_WEIGHTS, n),
        "referrer": rng.choice(_REFERRERS, size=n),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n),
        "load_time_ms": _blank_load_time(n),
    }
    pl_jitter = rng.uniform(0.0, 1.0, size=n)
    pl_ts = _START + _days_to_td64us(_TAIL_OFFSET_DAYS + pl_jitter)
    pl = {
        "user_id": tail_ids,
        "session_id": _session_ids(rng, n, "tail"),
        "event_name": np.full(n, "page_load"),
        "event_ts": pl_ts,
        "page": _weighted_choice(rng, _PAGES, _PAGE_WEIGHTS, n),
        "referrer": rng.choice(_REFERRERS, size=n),
        "device_type": _weighted_choice(rng, _DEVICES, _DEVICE_WEIGHTS, n),
        "load_time_ms": np.clip(
            rng.normal(_PRE_PAGE_LOAD_MEAN_MS, _PRE_PAGE_LOAD_SD_MS, size=n), 50.0, None
        ),
    }
    events_tail = _concat_dicts([pv, pl])

    order_jitter = rng.uniform(0.0, 1.0, size=n)
    order_ts = _START + _days_to_td64us(_TAIL_OFFSET_DAYS + order_jitter)
    item_count = rng.integers(1, 5, size=n).astype(np.int32)
    total_amount = _order_amounts(rng, np.ones(n))
    orders_tail = {
        "user_id": tail_ids,
        "ordered_at": order_ts,
        "status": np.where(rng.random(n) < _ORDER_REFUND_RATE, "refunded", "completed"),
        "currency": np.full(n, _ORDER_CURRENCY),
        "item_count": item_count,
        "total_amount": total_amount,
    }
    return events_tail, orders_tail


def _concat_dicts(parts: list[dict]) -> dict:
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


# ---------------------------------------------------------------------------
# Parquet schemas (exact column names/types from the task spec)
# ---------------------------------------------------------------------------

_TS = pa.timestamp("us")
_DATE = pa.date32()

SCHEMAS: dict[str, pa.Schema] = {
    "dim_user": pa.schema(
        [
            ("user_id", pa.int64()),
            ("signup_date", _DATE),
            ("country", pa.string()),
            ("acquisition_channel", pa.string()),
        ]
    ),
    "snap_user_plan": pa.schema(
        [
            ("user_id", pa.int64()),
            ("plan", pa.string()),
            ("valid_from", _TS),
            ("valid_to", _TS),
        ]
    ),
    "fact_assignment": pa.schema(
        [
            ("user_id", pa.int64()),
            ("experiment_id", pa.string()),
            ("variant", pa.string()),
            ("assigned_at", _TS),
        ]
    ),
    "fact_exposure": pa.schema(
        [
            ("user_id", pa.int64()),
            ("experiment_id", pa.string()),
            ("variant", pa.string()),
            ("exposed_at", _TS),
            ("surface", pa.string()),
        ]
    ),
    "fact_orders": pa.schema(
        [
            ("order_id", pa.int64()),
            ("user_id", pa.int64()),
            ("ordered_at", _TS),
            ("status", pa.string()),
            ("currency", pa.string()),
            ("item_count", pa.int32()),
            ("total_amount", pa.float64()),
        ]
    ),
    "events": pa.schema(
        [
            ("event_id", pa.int64()),
            ("user_id", pa.int64()),
            ("session_id", pa.string()),
            ("event_name", pa.string()),
            ("event_ts", _TS),
            ("page", pa.string()),
            ("referrer", pa.string()),
            ("device_type", pa.string()),
            ("load_time_ms", pa.float64()),
        ]
    ),
}


def _table(name: str, columns: dict) -> pa.Table:
    schema = SCHEMAS[name]
    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


# ---------------------------------------------------------------------------
# Partition orchestration
# ---------------------------------------------------------------------------

_PARTITION_ID_STRIDE = 10_000_000  # generous headroom vs. users-per-partition


def _generate_express_cohort(p: int, users_per_partition: int, seed: int) -> dict[str, dict]:
    """express_checkout's cohort for partition ``p``, drawn from its own stream.

    Everyone is assigned; reaching checkout triggers a user. Triggered users
    buy at their arm's rate after the trigger, untriggered users buy "buy now"
    at one rate in both arms after assignment.
    """
    rng = np.random.default_rng([seed, p, _EXPRESS_STREAM])
    user_ids = _EXPRESS_USER_ID_OFFSET + np.arange(
        p * users_per_partition + 1, (p + 1) * users_per_partition + 1
    )

    dim_user_cols = _gen_dim_user(rng, user_ids)
    snap_user_plan_cols = _gen_snap_user_plan(rng, user_ids, dim_user_cols["signup_date"])
    assignment_cols = _gen_fact_assignment(
        rng, user_ids, experiment_id=EXPRESS_EXPERIMENT_ID, start=_EXPRESS_START
    )
    variant = assignment_cols["variant"]
    assigned_at = assignment_cols["assigned_at"]
    exposure_cols, t_user_ids, t_variant, base_exposed_at = _gen_fact_exposure(
        rng,
        user_ids,
        variant,
        assigned_at,
        experiment_id=EXPRESS_EXPERIMENT_ID,
        trigger_rate=_EXPRESS_TRIGGER_RATE,
    )
    triggered_orders = _gen_fact_orders(
        rng,
        t_user_ids,
        t_variant,
        base_exposed_at,
        control_rate=_EXPRESS_CONTROL_PURCHASE_RATE,
        treatment_rate=_EXPRESS_TREATMENT_PURCHASE_RATE,
    )
    untriggered = ~np.isin(user_ids, t_user_ids)
    direct_orders = _gen_fact_orders(
        rng,
        user_ids[untriggered],
        variant[untriggered],
        assigned_at[untriggered],
        control_rate=_EXPRESS_DIRECT_PURCHASE_RATE,
        treatment_rate=_EXPRESS_DIRECT_PURCHASE_RATE,
    )
    rum_events = _gen_events_rum(rng, t_user_ids, base_exposed_at)
    retention_events, _retained_mask = _gen_events_retention(rng, user_ids, assigned_at)
    pre_events = _gen_events_pre(rng, user_ids, dim_user_cols["signup_date"])
    return {
        "dim_user": dim_user_cols,
        "snap_user_plan": snap_user_plan_cols,
        "fact_assignment": assignment_cols,
        "fact_exposure": exposure_cols,
        "fact_orders": _concat_dicts([triggered_orders, direct_orders]),
        "events": _concat_dicts([pre_events, rum_events, retention_events]),
    }


def _generate_partition(p: int, users_per_partition: int, seed: int) -> dict[str, pa.Table]:
    rng = np.random.default_rng([seed, p])

    user_ids = np.arange(p * users_per_partition + 1, (p + 1) * users_per_partition + 1)

    dim_user_cols = _gen_dim_user(rng, user_ids)
    snap_user_plan_cols = _gen_snap_user_plan(rng, user_ids, dim_user_cols["signup_date"])
    assignment_cols = _gen_fact_assignment(rng, user_ids, experiment_id=EXPERIMENT_ID, start=_START)
    exposure_cols, t_user_ids, t_variant, base_exposed_at = _gen_fact_exposure(
        rng,
        user_ids,
        assignment_cols["variant"],
        assignment_cols["assigned_at"],
        experiment_id=EXPERIMENT_ID,
        trigger_rate=_TRIGGER_RATE,
    )
    orders_cols = _gen_fact_orders(
        rng,
        t_user_ids,
        t_variant,
        base_exposed_at,
        control_rate=_CONTROL_PURCHASE_RATE,
        treatment_rate=_TREATMENT_PURCHASE_RATE,
    )
    rum_events = _gen_events_rum(rng, t_user_ids, base_exposed_at)
    retention_events, _retained_mask = _gen_events_retention(rng, t_user_ids, base_exposed_at)
    pre_events = _gen_events_pre(rng, user_ids, dim_user_cols["signup_date"])
    tail_events, tail_orders = _gen_tail(rng, user_ids)
    # Appended after checkout_redesign's rows, which keep their ids.
    express = _generate_express_cohort(p, users_per_partition, seed)

    all_orders = _concat_dicts([orders_cols, tail_orders, express["fact_orders"]])
    n_orders = len(all_orders["user_id"])
    assert n_orders < _PARTITION_ID_STRIDE, (
        f"partition {p}: {n_orders} orders exceeds _PARTITION_ID_STRIDE="
        f"{_PARTITION_ID_STRIDE}; order_id ranges would collide across partitions; "
        "raise _PARTITION_ID_STRIDE or shrink users_per_partition"
    )
    order_offset = p * _PARTITION_ID_STRIDE
    all_orders["order_id"] = order_offset + np.arange(n_orders, dtype=np.int64)

    all_events = _concat_dicts(
        [pre_events, rum_events, retention_events, tail_events, express["events"]]
    )
    n_events = len(all_events["user_id"])
    assert n_events < _PARTITION_ID_STRIDE, (
        f"partition {p}: {n_events} events exceeds _PARTITION_ID_STRIDE="
        f"{_PARTITION_ID_STRIDE}; event_id ranges would collide across partitions; "
        "raise _PARTITION_ID_STRIDE or shrink users_per_partition"
    )
    event_offset = p * _PARTITION_ID_STRIDE
    all_events["event_id"] = event_offset + np.arange(n_events, dtype=np.int64)

    def both(name: str, checkout_cols: dict) -> pa.Table:
        return _table(name, _concat_dicts([checkout_cols, express[name]]))

    return {
        "dim_user": both("dim_user", dim_user_cols),
        "snap_user_plan": both("snap_user_plan", snap_user_plan_cols),
        "fact_assignment": both("fact_assignment", assignment_cols),
        "fact_exposure": both("fact_exposure", exposure_cols),
        "fact_orders": _table("fact_orders", all_orders),
        "events": _table("events", all_events),
    }


_TABLE_FILENAMES = {
    "dim_user": "users.parquet",
    "snap_user_plan": "plans.parquet",
    "fact_assignment": "assignments.parquet",
    "fact_exposure": "exposures.parquet",
    "fact_orders": "orders.parquet",
    "events": "events.parquet",
}


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _write_partitioned(out: Path, table_name: str, p: int, table: pa.Table) -> None:
    part_dir = out / table_name / f"part={p:05d}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, part_dir / _TABLE_FILENAMES[table_name])


def generate(out: Path, partitions: int, users_per_partition: int, seed: int) -> dict:
    """Generate and write the full warehouse. Returns per-table row counts."""
    assert partitions * users_per_partition < _EXPRESS_USER_ID_OFFSET, (
        "checkout_redesign's user_id range would reach express_checkout's cohort; "
        "raise _EXPRESS_USER_ID_OFFSET or shrink partitions x users_per_partition"
    )
    row_counts: dict[str, int] = dict.fromkeys(_TABLE_FILENAMES, 0)

    # Clear each partitioned table's directory first. Without this, re-running
    # with FEWER partitions than a previous run leaves orphaned part=NNNNN
    # directories behind, silently mixing stale and fresh data for any
    # downstream consumer that globs partitions (the whole point of this layout).
    for name in _TABLE_FILENAMES:
        table_dir = out / name
        if table_dir.exists():
            shutil.rmtree(table_dir)

    for p in range(partitions):
        tables = _generate_partition(p, users_per_partition, seed)
        for name, table in tables.items():
            _write_partitioned(out, name, p, table)
            row_counts[name] += table.num_rows
    return row_counts
