# Count declared wins and observed launches

Use `summarize_decisions` to answer two different questions by a cutoff: how many eligible
experiments were declared winners, and how many actually launched? Start from the complete
eligible experiment list, not from the results you've received or the features you've shipped.
An `ExperimentArchive` keeps registrations and recorded events together; its decision roster
also derives a missing decision from an eligible saved run.

## Build a report

Use the organization's registration, decision and deployment records. For each record,
distinguish when it happened from when it was first available. Use timezone-aware times. The
cutoff includes observations available at that instant.

```python
from datetime import UTC, datetime

from increment.portfolio import (
    ArchivedMetric,
    DeploymentEvent,
    ExperimentArchive,
    ExperimentStop,
    TerminalDecision,
    summarize_decisions,
)
from increment.store import ParquetResultsStore


def at(day):
    return datetime(2026, 1, day, tzinfo=UTC)


archive = ExperimentArchive.create("archive.json")
archive.add_program(
    "checkout-v1",
    intervention_class="checkout",
    intervention="new checkout",
    comparator="current checkout",
    population="eligible checkout accounts",
    observation_window="first seven days after assignment",
    randomization_unit="account",
    control="current",
    treatment="new",
    one_fixed_look=True,
    independent_units=True,
    metrics={
        "revenue": ArchivedMetric(
            "seven-day revenue per assigned account v1",
            "USD",
            untransformed=True,
            finite_variance=True,
            positive_ratio_scale=True,
        )
    },
    rule_id="checkout-decision",
    rule_version="1",
    rule_available_at=at(1),
)
for eid in (
    "express-checkout",
    "payment-copy",
    "saved-address",
    "delivery-preview",
    "discount-entry",
):
    archive.register(
        eid,
        program="checkout-v1",
        setting=eid,
        independence_group=eid,
        registered_at=at(1),
    )
for eid, outcome in (
    ("express-checkout", "win"),
    ("payment-copy", "loss"),
    ("saved-address", "inconclusive"),
):
    archive.record(
        eid,
        TerminalDecision(
            outcome=outcome,
            occurred_at=at(3),
            available_at=at(3),
            rule_id="checkout-decision",
            rule_version="1",
        ),
    )
archive.record(
    "payment-copy",
    DeploymentEvent(launched=True, occurred_at=at(4), available_at=at(4)),
)
archive.record(
    "delivery-preview",
    ExperimentStop(reason="cancelled", occurred_at=at(2), available_at=at(2)),
)
archive.save()

store = ParquetResultsStore("runs")
report = summarize_decisions(archive.decision_roster(store, "checkout"), as_of=at(4))
print(f"Declared winners among eligible: {report.observed_win_fraction:.0%}")
print(f"Declared winners among completed: {report.completed_win_fraction:.1%}")
print(f"Observed launches: {report.n_launched}")
```

<!-- output -->
```text
Declared winners among eligible: 20%
Declared winners among completed: 33.3%
Observed launches: 1
```

There is one declared winner among five eligible experiments. Three have a final declaration
(`win`, `loss`, or `inconclusive`). The stopped and missing experiments stay in the first
denominator, not the second. A zero denominator gives `None` and a reason, not a zero win rate.
Neither fraction estimates how often a new idea truly works.

Only `payment-copy` has a launch observation in this example. Unknown deployment does not mean
“not launched.” To confirm no launch through the cutoff, supply `DeploymentEvent(launched=False,
...)` from a source that covers that instant; an older confirmation is retained in the row but
leaves deployment unknown. A documented `IntegrityFinding` appears once it is available and
does not rewrite the original declaration.

Inspect experiment-level facts in `report.rows`. A derived decision has a plain-sentence
`reason`; `decision_derived_from` names the run whose decision plan supplied it. The run holds
the thresholds and detailed evidence. To save the report locally, write
`report.model_dump_json(indent=2)` to a file.

## Bring past experiments into an archive

Export one registrations table and one events table from the old catalog. The events table has
one row per decision, stop, launch or integrity finding. Its `event` column uses `decision`,
`stop`, `deployment` or `integrity finding`; include `occurred_at` and `available_at` plus the
fields for that event. A decision row includes `outcome`, `rule_id`, `rule_version` and
`reason`. A decision with evidence is recorded with `record`, since `record_frame` has no
evidence column.

<!-- invisible-code-block: python
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from increment import AnalysisPlan, MetricSpec, Randomized, from_frame, run
from increment.portfolio import ArchivedMetric, ExperimentArchive
from increment.store import ParquetResultsStore

catalog_workspace = TemporaryDirectory()
catalog_root = Path(catalog_workspace.name)
catalog_dir = catalog_root / "catalog"
catalog_dir.mkdir()
history_dir = catalog_root / "history"
history_dir.mkdir()
archive_path = history_dir / "archive.json"

archive = ExperimentArchive.create(archive_path)
archive.add_program(
    "checkout-past-v1",
    intervention_class="checkout",
    intervention="historical checkout",
    comparator="current checkout",
    population="eligible checkout accounts",
    observation_window="first seven days after assignment",
    randomization_unit="account",
    control="control",
    treatment="treatment",
    one_fixed_look=True,
    independent_units=True,
    metrics={
        "value": ArchivedMetric(
            "seven-day value per assigned account v1",
            "units",
            untransformed=True,
            finite_variance=True,
        )
    },
    rule_id="checkout-decision",
    rule_version="1",
    rule_available_at=datetime(2026, 1, 1, tzinfo=UTC),
)
archive.save()

store = ParquetResultsStore(catalog_dir / "runs")
experiment_ids = ("catalog-derived", "catalog-recorded", "catalog-stopped")
spec = MetricSpec(name="value", type="mean", preferred_direction="increase")
plan = AnalysisPlan(primary="value")
saved_runs = []
for experiment_id in experiment_ids:
    frame = pd.DataFrame(
        {
            "unit": [f"{experiment_id}-{i}" for i in range(8)],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": [1.0, 1.01, 0.99, 1.0, 2.0, 2.01, 1.99, 2.0],
        }
    )
    experiment, reader = from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="arm",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[spec],
        plan=plan,
        experiment_id=experiment_id,
    )
    with reader:
        saved_runs.append(run(experiment, reader, results_store=store).run)

imported = datetime.now(UTC).replace(microsecond=0)
registered_dates = (
    datetime(2026, 1, 5, tzinfo=UTC),
    datetime(2026, 1, 12, tzinfo=UTC),
    datetime(2026, 1, 19, tzinfo=UTC),
)
experiments = pd.DataFrame(
    [
        {
            "experiment_id": experiment_id,
            "program": "checkout-past-v1",
            "setting": experiment_id,
            "independence_group": experiment_id,
            "protocol_id": f"registry/{experiment_id}/v1",
            "registered_at": registered_at.isoformat(),
            "pinned_at": saved_run.committed_at.isoformat(),
        }
        for experiment_id, registered_at, saved_run in zip(
            experiment_ids, registered_dates, saved_runs, strict=True
        )
    ]
)
events = pd.DataFrame(
    [
        {
            "experiment_id": "catalog-derived",
            "event": "deployment",
            "occurred_at": imported.isoformat(),
            "available_at": imported.isoformat(),
            "launched": True,
        },
        {
            "experiment_id": "catalog-recorded",
            "event": "decision",
            "occurred_at": imported.isoformat(),
            "available_at": imported.isoformat(),
            "outcome": "loss",
            "rule_id": "checkout-decision",
            "rule_version": "1",
            "reason": "The catalog recorded a loss.",
        },
        {
            "experiment_id": "catalog-stopped",
            "event": "stop",
            "occurred_at": imported.isoformat(),
            "available_at": imported.isoformat(),
            "reason": "The rollout was paused.",
        },
    ]
)
experiments.to_csv(catalog_dir / "experiments.csv", index=False)
events.to_csv(catalog_dir / "events.csv", index=False)
-->

```python
import pandas as pd

from increment.portfolio import ExperimentArchive, summarize_decisions

experiments = pd.read_csv(catalog_dir / "experiments.csv", dtype=str)
events = pd.read_csv(
    catalog_dir / "events.csv",
    dtype={
        "experiment_id": str,
        "event": str,
        "outcome": str,
        "rule_id": str,
        "rule_version": str,
        "reason": str,
    },
)
times = ("registered_at", "pinned_at", "registration_available_at", "rule_available_at")
for column in (*times, "enrollment_start"):
    if column in experiments:
        experiments[column] = pd.to_datetime(experiments[column], utc=True)
for column in ("occurred_at", "available_at"):
    events[column] = pd.to_datetime(events[column], utc=True)

archive = ExperimentArchive.open(archive_path)
archive.register_frame(experiments.drop(columns="pinned_at").assign(backfilled=True))
archive.record_frame(events)
for experiment_id, pinned_at in experiments[["experiment_id", "pinned_at"]].itertuples(
    index=False, name=None
):
    (saved_run,) = store.saved_runs(experiment_id)
    archive.add_run(store, saved_run, pinned_at=pinned_at)
archive.save()
report = summarize_decisions(archive.decision_roster(store, "checkout"), as_of=imported)
```

Declare `rule_available_at` as the real adoption date, on or before every catalog date recorded
as a decision. A derived row uses the archive's effective `rule_id` and `rule_version`, while
the thresholds come from that run's own plan; the plan hash is the decision evidence digest.
Declare the rule that plan implements. A run analyzed with more arms than the registered pair
has no derived decision because its verdict covers every arm. A run without a decision plan,
with an integrity failure, or with a recorded stop or integrity finding also needs a recorded
decision. A recorded decision overrides the derived one; `decision_derived_from` is `None` for
that declaration. `recorded_events` lists facts that can be corrected with `remove_event` and
`record`. A derived decision is not a recorded event; record one to override it. The stop an
exclusion adds is not a recorded event and cannot be removed; an exclusion cannot be undone.

A rule adopted after a run dates a derived decision no earlier than its adoption. A decision
cannot predate its rule: state the rule's actual adoption time with `rule_available_at`, and
re-date it before recording any decision under it. A run saved after its catalog pin can only be
pinned at or after `saved_run.committed_at`; its derived decision is dated at the pin, so an
earlier cutoff shows `missing`. To preserve an earlier catalog decision date, import it as a
recorded event, with the rule (and, without backfill, registration availability) already
available then.

Set `backfilled=True` for a registration entered after the experiment's results. Its
`registered_at` is the registration date when the catalog holds it, as the example passes
through, else the import time. Pins and events dated before `registered_at`, or before the
registration became available, are then accepted, but the experiment counts only from
`registered_at`; the roster row shows `backfilled`. Using the import time instead hides every
backfilled experiment from a report dated before the import, so use it only when the catalog
has no registration date. `selection="outcome_independent"` for a backfilled program is valid
only if the import includes every experiment in that program regardless of result.

`register_frame` and `record_frame` accept timezone-aware values. Convert CSV columns before
import with `pd.to_datetime(column, utc=True)`. Each import is all-or-nothing. A missing or
unknown column refuses before any row is read; otherwise every row is checked, and a row
refusal is the first refusing row's: `model` names that row and `field`
its column, and `context["rows"]` lists every refusing row in table order with its `position`
(counted from 0), `experiment_id`, `code` and `field`. If an import was accepted but the
values were wrong throughout (for example, a shifted timezone or a misread outcome column),
rebuild into a new file from the corrected tables with `ExperimentArchive.create`, both frame
imports and the saved-run loop; do not correct events one at a time.


## Without an archive

For records kept outside an `ExperimentArchive`, build `PortfolioExperiment` rows from the
complete registration and decision records, then pass them to `summarize_decisions`. Use the
archive route when a saved run can supply the decision or when the registrations and events
should be kept together.

```python
from datetime import UTC, datetime

from increment.portfolio import PortfolioExperiment, TerminalDecision, summarize_decisions

registered = datetime(2026, 1, 1, tzinfo=UTC)
decided = datetime(2026, 1, 3, tzinfo=UTC)
roster = (
    PortfolioExperiment(
        experiment_id="checkout-copy",
        intervention_class="checkout",
        registered_at=registered,
        registration_available_at=registered,
        rule_id="checkout-decision",
        rule_version="1",
        decisions=(
            TerminalDecision(
                outcome="win",
                rule_id="checkout-decision",
                rule_version="1",
                occurred_at=decided,
                available_at=decided,
            ),
        ),
    ),
)
report = summarize_decisions(roster, as_of=decided)
```


## Correct a recorded fact

Use `recorded_events(experiment_id)` to find the exact saved event. Correct it with
`remove_event(experiment_id, event)` followed by `record(experiment_id, corrected_event)`. A
derived decision is not a recorded event; record a decision to override it. An exclusion's stop
is also not a recorded event, and exclusions cannot be undone.

## Stop or exclude

Record `ExperimentStop` when an experiment stopped but its run remains eligible evidence.
Use `exclude` when the run must leave the program's evidence set; excluding after removing a run
means its outcome was seen and prevents an outcome-independent claim.

## Rule dates and damaged runs

The effective rule's `rule_available_at` is the earliest date a derived decision can have.
When a rule was adopted after the run, derived decisions use the adoption date and earlier
cutoffs leave the experiment out. A rule defaulted to today can be re-dated by restating it with
its actual adoption time before recording decisions. Policy replay treats a derived decision as
made under that rule at its derived date: archived `ShipEvidence` counts only when its
`decision_at` equals that date; otherwise the row is `no_contemporaneous_evidence`. To replay
against earlier evidence, date the rule's real adoption with `rule_available_at`.

`decision_roster` opens the current saved run for each undecided experiment on every call. If
run validation or `decide` refuses, restore the saved run or record the experiment's decision;
the failure is not converted into a missing row.
## Check a declaration against saved results

An experiment-level declaration may refer to the material used to make the decision. Attach it as `DecisionEvidence` only if it belongs to that experiment and was already available at decision time. The report checks these two facts using the supplied record; it does not verify the contents of an external reference. A declaration without an attachment is still counted.

For native family results, select the exact event your organization recorded from `DecisionLog.events`, not the latest look. Append it to a new in-memory `DecisionLog()` and call `replay(resolve, registration)` with the original registration. Pass a function that opens the expected saved run as `resolve`. Replay checks the run and the original family outcome before you record its digest, family ID, run ID and the archive's first availability time. Family rejection does not by itself declare an experiment a winner. See [saving and replaying analysis evidence](../reference/artifacts-and-replay.md).

To estimate what a rollout changed, use [a randomized comparison and the original assignments](program-impact.md), not the declared wins or launch counts.

## Compare two ship thresholds on past decisions

Use `compare_ship_rules` to find which recommendations would change if you changed only the cutoff. Supply the complete decision report, the old and proposed thresholds, and the score and guardrail results used for each original decision. A higher score must favor shipping. Keep the score definition and guardrails the same. An experiment's declared win, an operator's choice, and an actual launch are not the rule's recommendation.

This example uses one final decision. The archived score of `0.93` cleared the guardrails but was below the original cutoff of `0.95`. The revised score of `0.97` arrived after the decision and does not enter the comparison.

```python
from datetime import UTC, datetime

from increment.portfolio import (
    PortfolioExperiment,
    ShipEvidence,
    ShipRule,
    TerminalDecision,
    compare_ship_rules,
    summarize_decisions,
)

registered = datetime(2025, 1, 1, tzinfo=UTC)
decided = datetime(2025, 2, 1, tzinfo=UTC)
revised = datetime(2025, 3, 1, tzinfo=UTC)
ledger = summarize_decisions(
    (
        PortfolioExperiment(
            experiment_id="checkout-copy",
            intervention_class="checkout",
            registered_at=registered,
            registration_available_at=registered,
            rule_id="checkout",
            rule_version="v1",
            decisions=(
                TerminalDecision(
                    occurred_at=decided,
                    available_at=decided,
                    rule_id="checkout",
                    rule_version="v1",
                    outcome="win",
                ),
            ),
        ),
    ),
    as_of=revised,
)
old = ShipRule(
    rule_id="checkout",
    version="v1",
    score_id="checkout-benefit",
    guardrails_id="complaints-v1",
    threshold=0.95,
)
proposed = ShipRule(
    rule_id="checkout",
    version="v2",
    score_id="checkout-benefit",
    guardrails_id="complaints-v1",
    threshold=0.90,
)
facts = ShipEvidence(
    experiment_id="checkout-copy",
    decision_at=decided,
    available_at=decided,
    rule_id="checkout",
    rule_version="v1",
    score_id="checkout-benefit",
    guardrails_id="complaints-v1",
    score=0.93,
    guardrails_passed=True,
    original_recommendation="no_ship",
)
later = facts.model_copy(update={"available_at": revised, "score": 0.97})
comparison = compare_ship_rules(ledger, old=old, proposed=proposed, evidence=(facts, later))
print(comparison.no_ship_to_ship)
```

<!-- output -->
```text
1
```

Each eligible experiment remains in `comparison.rows`, even if it stopped or lacks the facts needed to compare the rules. In those cases the two recommendations are unknown, and `reason` explains why. If the original rule can't reproduce a recommendation from complete archived facts, check that you have its exact version and inputs. When using saved native family tests, [verify the original run](#check-a-declaration-against-saved-results) separately. A family cutoff is not the ship score in this example.

One recommendation would change. That doesn't tell you what the new policy would do to outcomes or whether anyone would follow its recommendation. For impact, [compare separately randomized policies](program-impact.md#compare-decision-policies).

## Compare alternatives in one experiment

To compare alternatives across several metrics rather than count decisions, see [Compare experiment trade-offs](portfolio-tradeoffs.md).
