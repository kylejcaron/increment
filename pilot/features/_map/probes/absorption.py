"""Factor absorption on a moment table (rows as in tests/test_absorption.py)."""

import numpy as np
import pyarrow as pa

from increment.estimators import absorb_factor

rng = np.random.default_rng(4)
rows = []
for level in range(45):
    b = rng.normal(0.0, 2.0)
    for group, eff in (("control", 0.0), ("treatment", 1.5)):
        y = b + eff + rng.normal(0.0, 1.0, 60)
        ref = float(y.mean())
        rows.append(
            {
                "country": f"c{level}",
                "group_id": group,
                "n": len(y),
                "ref_y": ref,
                "cy1": float(np.sum(y - ref)),
                "cy2": float(np.sum((y - ref) ** 2)),
            }
        )
print(absorb_factor(pa.Table.from_pylist(rows), factor="country", control="control"))
