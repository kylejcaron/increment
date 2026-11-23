# Compare two rankers in a mixed display

Use ranking credit to describe which ranker's exclusive candidates received the first eligible click. It does not estimate what would happen to clicks or conversion if you switched to either ranker on its own.

## Check your display logs

Fix the ranker versions, position limit, click rule and observation period before collecting results. Use one logged query per independent unit. Retain both rankers' ordered candidate lists, the randomized first chooser, the actual display and the first eligible click. Include eligible queries with no click.

```python
from increment.estimators import InterleavedQuery, estimate_ranking_credit

query = InterleavedQuery(
    unit_id="session-1",
    candidates_a=("a", "b", "c", "d"),
    candidates_b=("b", "e", "a", "f"),
    first_chooser="A",
    displayed=("a", "b", "c", "e"),
    first_click="c",
)
result = estimate_ranking_credit([query], positions=4)
print(result.a_credits)  # 1
```

The display alternates rankers, skipping items already shown. If one list is exhausted, the other supplies the remaining positions. `c` appears only in A's original list and credits A. A click on `b`, which both proposed, is neutral. So is no click.

`mean_credit` is A credits minus B credits divided by all eligible queries, including neutral queries. `a_fraction_among_credited` omits neutral queries and is unavailable when neither ranker got credit.

This is a descriptive check of supplied query records, not a query-serving tool or an option on `run()`. A fair starting coin does not make credit symmetric: if B has no candidates, neither starting choice can credit B. The result has no p-value. It does not adjust for repeated users, CUPED, ratio outcomes, winsorization, breakouts, multiplicity or repeated looks.
