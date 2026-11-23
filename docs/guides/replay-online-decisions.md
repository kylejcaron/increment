# Replay registered online discoveries

Use `replay_online_discoveries` to audit which discoveries a registered program
had recorded by a reporting time. Replay does not launch tests, generate
statistical evidence, or let you build a new family from past results.

## Collect the original records

1. **Family registration.** Load the program ID, direction, null, error rate
   `q`, and launch weights. Use one immutable slot per directional comparison,
   in its original order. Each slot names the hypothesis, experiment, contrast,
   metric, evidence procedure, scheduled cut and submission deadline. Fix
   these choices before assigned units or outcomes can influence them. Supply
   weights as integers or `Fraction` values; they must be nonnegative and sum
   to at most one. Use a `Fraction` for `q`, strictly between zero and one.
2. **Append log.** Load the launches and terminal readings with their original
   append positions and commit times. Each launch references its family's
   `registration_digest` and a one-based slot number. Do not renumber the log,
   reuse a skipped slot, or substitute a later export timestamp.
3. **Independent receipts.** For each terminal reading, load the separately
   retained receipt from its scheduled cut. The receipt must agree with the
   log on the family registration, slot, cut, run ID, manifest digest, external
   validity record and original e-value. Do not create the independent receipt
   by copying the reading you want to check. `registration_digest` covers only
   the fixed design, so attaching the receipts does not change it. The run ID
   and manifest digest come from the completed run, not the registration.

An e-value is a nonnegative statistic whose expectation under its null is at
most one. The receipt must refer to an external basis for validity for this
specific procedure, comparison and cut; checking its identity does not prove
validity. Do not supply a posterior probability, an ad hoc conversion of a
p-value, an unvalidated stopped result, or the largest of several readings.
This replay does not validate how a procedure handled adjustment (including
CUPED), ratios, clustering, winsorization or breakouts. It does not change
corrections within an experiment.

## Read the replay

Pass the log and family to `replay_online_discoveries(..., family=family,
as_of=report_time)`. Times must include a time zone and are normalized to UTC.
For a reading, the scheduled cut must be no later than its first availability,
which must be no later than its commit time. The report uses only records
committed at or before `as_of`. It checks for conflicts and out-of-order
commit times only among those records. If two records claim the same append
position but only one has been committed by `as_of`, the other has no effect
until its own commit time.

If a decision and a launch share a commit time, the decision counts at launch
only if its append position is earlier. Input file order does not matter.
Exact copies of original records keep their original append positions and
count once; a second reading, changed registration or wrong cut is an error.

The replay returns one row per committed launch. It records the number of
prior discoveries `d` and fixes that slot's threshold at `q * weight * (1 + d)`.
At the original cut, the reading gives a `discovered` decision when the exact
product of the threshold and e-value reaches one. A zero-weight slot can never
be a discovery. `not_discovered` means an on-time reading fell short. `unset`
means no terminal reading was committed by the report time. `late` means the
reading was committed after its deadline; it is visible for audit but cannot
be a discovery. Neither absence nor lateness is evidence against an effect.

This small synthetic example shows the records you pass. In an audit, load
`receipt` from the independent archive, `reading` from the append log, and
keep the original commit times.

```python
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction

from increment.portfolio import (
    FixedCutEValueReceipt,
    OnlineTestingFamily,
    OnlineTestingSlot,
    RegisteredLaunch,
    TerminalEValue,
    replay_online_discoveries,
)

launch_at = datetime(2026, 1, 1, tzinfo=UTC)
cut = datetime(2026, 1, 8, tzinfo=UTC)
deadline = datetime(2026, 1, 9, tzinfo=UTC)
family = OnlineTestingFamily(
    family_id="checkout",
    direction="greater",
    null_id="no-increase-in-orders",
    q=Fraction(1, 10),
    weights=(1,),
    slots=(
        OnlineTestingSlot(
            hypothesis_id="checkout-faster-orders",
            experiment_id="checkout-a",
            contrast_id="treatment-control",
            metric_id="orders-per-user",
            procedure_id="orders-fixed-cut-v1",
            cut_at=cut,
            deadline=deadline,
        ),
    ),
)
launch = RegisteredLaunch(
    family_digest=family.registration_digest,
    slot=1,
    sequence=1,
    occurred_at=launch_at,
    available_at=launch_at,
    committed_at=launch_at,
)
receipt = FixedCutEValueReceipt(
    family_digest=family.registration_digest,
    slot=1,
    cut_at=cut,
    run_id="checkout-a-terminal",
    manifest_digest="sha256:" + "a" * 64,
    validity_id="review-orders-fixed-cut-v1",
    e_value=10,
)
reading = TerminalEValue(
    sequence=2,
    receipt=receipt,
    available_at=cut,
    committed_at=deadline,
)
report = replay_online_discoveries(
    (launch, reading),
    family=replace(family, receipts=(receipt,)),
    as_of=deadline,
)
assert report.n_discovered == 1
```

## Check the decision arithmetic

For `q = 1/10` and weights `(1/2, 1/3, 1/6)`, suppose A and B launch, B's
reading commits, C launches and finishes, then A's reading commits:

| Slot | Prior discoveries at launch | Threshold | Decision |
| --- | ---: | ---: | --- |
| A | 0 | `1/20` | `E = 20`: discovered |
| B | 0 | `1/30` | `E = 30`: discovered |
| C | 1 | `1/30` | `E = 29`: not discovered |

The replay reports two discoveries even if the log files repeat each
original reading.
Another C reading with `E = 31` cannot replace the one in the archive.

For one true null, suppose a single reading has `E = 10` with probability
`1/10` and zero otherwise. Its expectation is one, and a test at threshold
`1/10` rejects with probability `1/10`. Picking the maximum of three
independent such readings instead rejects with probability
`1 - (9/10)^3 = 271/1000 = 0.271`. That maximum is not a valid replacement.
For the fixed registered family, [e-LOND](https://arxiv.org/abs/2311.06412)
bounds the expected false-discovery proportion by `q` when the inputs are
valid for their registered nulls. It does not require independent e-values
across slots, but it does not make an invalid reading valid.
