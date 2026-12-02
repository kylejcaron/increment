"""Smoke-test core Increment at the core-only dependency floors.

Run without optional extras: the core floor session installs FLOOR_PINS alone,
so this module must import and analyse with core dependencies only. It covers
the public analysis path and the PyYAML-backed semantics loader.
"""

from __future__ import annotations

import sys
from random import Random

import pyarrow as pa
import yaml

import increment
from increment.semantics import loader


def main() -> int:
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
    readout = increment.run(experiment, reader).readout()
    if not readout:
        print("empty readout", file=sys.stderr)
        return 1
    if yaml.safe_load("a: 1") != {"a": 1}:
        print("PyYAML round trip failed", file=sys.stderr)
        return 1
    if not hasattr(loader, "load"):
        print("semantics loader missing load()", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
