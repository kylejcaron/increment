# Estimate how two changes interact

Use a 2×2 experiment when you want to know whether one change works differently with the other change turned on. Assign each unit once to one of the four combinations. Record the joint assignment probabilities before enrollment: you do not have to choose the two levels with independent draws.

## Estimate the interaction

Supply one complete outcome per assigned unit at the same fixed horizon. List two or more independent units in each cell. The first listed level of each factor is its reference.

```python
from increment.estimators import (
    FactorialDesign,
    FactorialUnit,
    estimate_factorial_interaction,
)

assignment = FactorialDesign(
    first_factor="checkout",
    first_levels=("old", "new"),
    second_factor="offer",
    second_levels=("none", "shown"),
    # Old/none, new/none, old/shown, new/shown.
    cell_probabilities=(0.4, 0.1, 0.1, 0.4),
)
outcomes = {
    ("old", "none"): (9, 11),
    ("new", "none"): (10, 12),
    ("old", "shown"): (11, 13),
    ("new", "shown"): (16, 18),
}
rows = [
    FactorialUnit(f"{checkout}/{offer}/{i}", checkout, offer, value)
    for (checkout, offer), values in outcomes.items()
    for i, value in enumerate(values)
]
result = estimate_factorial_interaction(rows, design=assignment)
print(result.effect)  # 4.0
```

The checkout adds 1 outcome unit without the offer and 5 with it. The interaction is 4 outcome units, not 4%. It does not depend on the relative number assigned to each cell. The approximate 95% interval here is −1.55 to 9.55; this example does not establish a nonzero interaction. Read `result.cells` to see which outcomes produced each mean.

The interval uses the cells' separate sample variances and is approximate, especially with very small cells. The estimate is still reported if every cell is constant or if rounding prevents the bounds from enclosing the estimate; in either case the interval is unavailable.

## When to use a different route

This method takes explicit assigned-unit records, not an existing `run()` or a warehouse definition. It assumes independent randomized units and a fixed-horizon additive mean. It does not estimate interaction from overlapping experiments, named arm labels alone, cluster assignment, ratios, or repeated looks. CUPED, winsorization, breakouts and multiplicity roles are not options on this contrast. If you report several interactions, do not read each interval as a simultaneous guarantee.
