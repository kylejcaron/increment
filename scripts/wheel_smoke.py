"""Use the installed wheel as a user would, from a folder outside the checkout.

With numpy, scipy, narwhals and Polars alone it analyzes a dataframe and sizes an experiment. With
`--warehouse`, for an install of `increment[demo]`, it also analyzes a table in DuckDB and loads a
file of definitions.
"""

import argparse
import sys
import tempfile
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl

import increment as incr

CHECKOUT = Path(__file__).resolve().parent.parent
EXTRAS = ("ibis", "sqlglot", "duckdb", "pandas", "pyarrow", "yaml", "increment_metrics")
DEFINITIONS = """
fact_sources:
  - name: payments
    sql: SELECT *, 'paid' AS event FROM payments
    timestamp_column: paid_at
    entities: [user_id]
    facts: [{name: paid, column: amount}]
metrics:
  - {name: spend, type: mean, entity: user_id, fact: paid, aggregation: sum, window_days: 7}
exposures:
  - {name: seen, sql: "SELECT user_id AS unit_id, seen_at AS ts, arm AS group_id FROM exposures"}
experiments:
  - name: checkout
    exposure: seen
    unit: user_id
    start: 2025-03-03
    end: 2025-03-07
    observation_end: 2025-03-14
    control_group: old
    allocation: {old: 0.5, new: 0.5}
    plan: {primary: spend}
"""


def check(true: object, message: str) -> None:
    if not true:
        raise SystemExit(f"wheel_smoke: {message}")


def users() -> pl.DataFrame:
    """2,000 users, half in each arm; the new one adds 3 to a spend of 20."""
    new = np.arange(2_000) % 2 == 1
    spend = np.random.default_rng(7).normal(20 + 3 * new, 5)
    return pl.DataFrame(
        {"user_id": np.arange(2_000), "arm": np.where(new, "new", "old"), "spend": spend}
    )


def check_installed(expected: str | None) -> None:
    check(incr.__file__, "increment is not installed; an empty folder of that name was imported")
    package = Path(incr.__file__).resolve().parent
    check(package != CHECKOUT / "increment", f"imported from the checkout: {package}")
    check((package / "py.typed").is_file(), "py.typed is missing: type checkers ignore the package")
    installed = version("increment")
    check(incr.__version__ == installed, f"__version__ is {incr.__version__}, not {installed}")
    check(expected in (None, installed), f"{installed} is installed, not {expected}")


def check_dataframe() -> None:
    result = incr.analyze(users(), metrics=[incr.mean("spend")], arm="arm", control="old")
    row = result.row(metric="spend")
    check(row.finding == "higher", f"a rise of 15% in a dataframe was read as {row.finding}")
    try:
        page = str(incr.dashboard.html(result))
    except ModuleNotFoundError as absent:  # as after a bare install
        page = str(absent)
        check("increment[dashboard]" in page, f"the page does not say what to install: {page}")
    else:
        check("<style>" in page, "the page has no style")
    plan = incr.sample_size(incr.Baseline.conversion(0.10), lift=0.10)
    reached = incr.power(incr.Baseline.conversion(0.10), lift=0.10, n_control=plan.n_control)
    check(reached.power >= plan.power, f"{plan.n_control} users per arm give {reached.power}")


def check_warehouse() -> None:
    import ibis

    con = ibis.duckdb.connect()
    con.create_table("users", users())
    con.raw_sql("""
        CREATE TABLE exposures AS SELECT user_id, arm, TIMESTAMP '2025-03-03' AS seen_at FROM users;
        CREATE TABLE payments AS  -- the second one is after the 7 days, and shows they are over
            SELECT user_id, spend AS amount, day AS paid_at
            FROM users, (VALUES (TIMESTAMP '2025-03-04'), (TIMESTAMP '2025-03-14')) days(day);
    """)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "checkout.yaml").write_text(DEFINITIONS)
        definitions = incr.warehouse.load(folder, con)
        spec = definitions.spec("checkout")
        loaded = incr.analyze(definitions.exposures("checkout"), spec).row(metric="spend")
    written = incr.Exposures(
        con.table("exposures"),
        unit="user_id",
        arm="arm",
        exposed="seen_at",
        start="2025-03-03",
        end="2025-03-07",
        observed_through="2025-03-14",
        measures={
            "spend": incr.measure.total(
                incr.measure.Events(con.table("payments"), time="paid_at"), "amount", days=7
            )
        },
    )
    direct = incr.analyze(written, metrics=[incr.mean("spend")], control="old").row(metric="spend")
    check(direct.finding == "higher", f"a rise of 15% in DuckDB was read as {direct.finding}")
    check(loaded.effect == direct.effect, "the definitions file gives another effect")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-version", help="the version that has to be installed")
    parser.add_argument("--warehouse", action="store_true", help="increment[demo] is installed")
    options = parser.parse_args()
    check_installed(options.expected_version)
    if options.warehouse:
        check_warehouse()
    else:
        extras = [name for name in EXTRAS if find_spec(name)]
        check(not extras, f"a bare install brings {extras}")
    check_dataframe()
    print(f"wheel_smoke: OK, increment {incr.__version__} on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
