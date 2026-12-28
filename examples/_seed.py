"""One experiment's table of events, made up, for `cuped.py`.

`analytics.event_log` has a row per event: `event_at`, `user_id`, `event` (`page_view`, `purchase` or
`session_end`), the `duration_s` of a session, and on the page view that enrols a user
`experiment_id` and `group_id`. One propensity of each user drives what came before and after.
"""

import numpy as np
import pyarrow as pa

START = np.datetime64("2025-01-15T00:00:00", "us")
HOUR, DAY = 3600, 86_400
SCHEMA = pa.schema(
    [
        ("event_at", pa.timestamp("us")),
        ("user_id", pa.string()),
        ("event", pa.string()),
        ("duration_s", pa.float64()),
        ("experiment_id", pa.string()),
        ("group_id", pa.string()),
    ]
)


def seed_event_log(con, *, n_units: int = 4000, seed: int = 2025) -> None:
    """Create `analytics.event_log` in a DuckDB connection of Ibis, with 14 days before entry."""
    # A stream of its own for each kind of event: a change of one leaves the others as they are.
    people, purchases, sessions, before = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)
    )
    users = np.array([f"u{at:05d}" for at in range(n_units)])
    propensity = people.normal(size=n_units)
    treated = np.zeros(n_units)
    treated[people.permutation(n_units)[: n_units // 2]] = 1.0
    entered = people.integers(0, 17, size=n_units) * DAY + 9 * HOUR

    def rows(unit, second, event, duration_s=None, *, enrols: bool = False) -> pa.Table:
        arm = np.where(treated[unit] > 0, "treatment", "control")
        columns = {
            "event_at": START + second.astype("timedelta64[s]"),
            "user_id": users[unit],
            "event": np.full(len(unit), event),
            "duration_s": duration_s,
            "experiment_id": np.full(len(unit), "new_onboarding_v2") if enrols else None,
            "group_id": arm if enrols else None,
        }
        return pa.table(
            [
                pa.nulls(len(unit), field.type)
                if columns[field.name] is None
                else pa.array(columns[field.name], type=field.type)
                for field in SCHEMA
            ],
            schema=SCHEMA,
        )

    def earlier(unit) -> np.ndarray:
        """Noon, 1 to 14 days before each unit entered."""
        return entered[unit] - before.integers(1, 15, size=len(unit)) * DAY + 3 * HOUR

    everyone = np.arange(n_units)
    log = [rows(everyone, entered, "page_view", enrols=True)]

    chance = 1.0 / (1.0 + np.exp(1.1 - 0.75 * propensity - 0.50 * treated))
    buyer = np.flatnonzero(purchases.random(n_units) < chance)
    bought = entered[buyer] + purchases.integers(1, 14, size=len(buyer)) * DAY + 3 * HOUR
    log.append(rows(buyer, bought, "purchase"))

    unit = np.repeat(everyone, sessions.poisson(np.exp(0.55 + 0.63 * propensity + 0.10 * treated)))
    began = entered[unit] + sessions.integers(0, 7, size=len(unit)) * DAY
    began += sessions.integers(1, 12, size=len(unit)) * HOUR
    length = sessions.lognormal(4.9 + 0.45 * propensity[unit] + 0.12 * treated[unit], 0.5).round()
    log.append(rows(unit, began + length.astype(int), "session_end", length))

    unit = np.repeat(everyone, before.poisson(np.exp(-0.90 + 0.70 * propensity)))
    log.append(rows(unit, earlier(unit), "purchase"))
    unit = np.repeat(everyone, before.poisson(np.exp(2.00 + 0.63 * propensity)))
    length = before.lognormal(4.9 + 0.45 * propensity[unit], 0.20).round()
    log.append(rows(unit, earlier(unit), "session_end", length))

    con.raw_sql("CREATE SCHEMA IF NOT EXISTS analytics")
    con.create_table("event_log", pa.concat_tables(log), database="analytics", overwrite=True)
