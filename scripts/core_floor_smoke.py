"""Smoke-test core Increment at the core-only dependency floors.

The core floor session installs only core floors, so this module must import and
analyse with core dependencies alone. It checks that the optional-extra packages
are absent, runs the public analysis path, and loads a definitions document
through the PyYAML-backed semantics loader. Fact sources validate their SQL with
sqlglot, which only the warehouse extra installs, so the loader check uses a
document without them.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from random import Random

import pyarrow as pa

import increment
from increment.semantics.loader import load

OPTIONAL_EXTRA_PACKAGES = ("pandas", "sqlglot")


def _check_analysis() -> None:
    rng = Random(7)
    n = 500
    variant = ["treatment" if rng.random() < 0.5 else "control" for _ in range(n)]
    lift = [1.08 if v == "treatment" else 1.0 for v in variant]
    table = pa.table(
        {
            "user_id": list(range(n)),
            "variant": variant,
            "revenue": [rng.expovariate(1 / 10) * x for x in lift],
        }
    )
    experiment, reader = increment.from_frame(
        table,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=["revenue"],
    )
    frame = increment.run(experiment, reader).to_frame(columns="summary")
    if not isinstance(frame, pa.Table):
        raise AssertionError(f"core result frame is {type(frame).__name__}, expected pyarrow.Table")
    rows = frame.to_pylist()
    revenue = [row for row in rows if row["metric"] == "revenue" and row["group_id"] == "treatment"]
    if len(revenue) != 1:
        raise AssertionError(f"expected one treatment revenue row, found {len(revenue)}")
    row = revenue[0]
    if row["failure_code"] is not None:
        raise AssertionError(f"revenue refused: {row['failure_code']}")
    for field in ("lift", "lb", "ub"):
        if row[field] is None:
            raise AssertionError(f"revenue {field} is unavailable")


def _check_loader() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "definitions.yaml"
        path.write_text("dialect: duckdb\n")
        defs = load(path)
    if defs.dialect != "duckdb":
        raise AssertionError(f"definitions dialect round-tripped as {defs.dialect!r}")


def main() -> int:
    present = [name for name in OPTIONAL_EXTRA_PACKAGES if importlib.util.find_spec(name)]
    if present:
        print(
            f"optional-extra packages installed in a core-only environment: {present}",
            file=sys.stderr,
        )
        return 1
    _check_analysis()
    _check_loader()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
