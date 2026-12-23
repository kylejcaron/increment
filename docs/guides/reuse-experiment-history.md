# Reuse saved experiments across analyses

Use the same original results for three different questions:

| Question | API | Inputs it retains |
|---|---|---|
| What effect do independent replications share? | `increment.synthesis` | The declared experiment roster and each sampling estimate. |
| How do measured effects vary together across experiments? | `increment.portfolio.EvidenceCorpus` | Original result identities and, when captured, joint covariance. |
| What prior should I use for a new comparable experiment? | `increment.historical_prior` | Original estimates and their sampling standard errors. |

These formats serve different questions. Build them from one
[experiment archive](replication-synthesis.md#results-in-a-store): it records each
program's intervention, metric definitions, measurement window and arm labels
once, and each experiment's ID and independence group once, so synthesis and the
corpus read the same registrations. A shared label does not establish
independence: shared users or controls need a different analysis.

## Capture once, then reuse the original results

Four markets independently randomized eligible checkout accounts. Revenue is a
seven-day difference in dollars per assigned account: `new` minus `current`,
not percentage lift. Each market has its own accounts and control group.
Different account IDs help keep them separate; IDs alone don't prove independence.

Register all four markets in the archive before looking at their results. Save
each paired capture to the results store and add it with `paired=`: the archive
records the run's location and manifest hash, and keeps the paired summary in
its `paired_dir`. The run alone suffices for revenue synthesis and prior
history, but not for recovering cross-metric covariance.

```python
from datetime import UTC, datetime

import numpy as np
import polars as pl

from increment import MetricSpec, Randomized, from_frame
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior
from increment.portfolio import (
    ArchivedMetric,
    EvidenceCorpus,
    ExperimentArchive,
    JointProtocol,
    capture_joint,
    estimate_trial_relationship,
)
from increment.store import ParquetResultsStore
from increment.synthesis import synthesize

metrics = ("revenue", "latency", "sessions")
markets = ("east", "north", "south", "west")
effects = ((0.6, -0.2, 0.1), (-0.4, 0.5, 0.3), (0.5, 0.4, -0.3), (-0.3, -0.5, -0.2))


def paired_capture(eid, revenue, latency, sessions):
    units = pl.DataFrame(
        {
            "unit": [f"{eid}/{i}" for i in range(400)],
            "arm": ["current"] * 200 + ["new"] * 200,
            "revenue": [10.0 + i % 4 + (revenue if i >= 200 else 0) for i in range(400)],
            "latency": [60.0 + i % 5 + (latency if i >= 200 else 0) for i in range(400)],
            "sessions": [2.0 + i % 2 + (sessions if i >= 200 else 0) for i in range(400)],
        }
    )
    experiment, reader = from_frame(
        units,
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=eid,
        metrics=[MetricSpec(name=name) for name in metrics],
        design=Randomized(
            control_group="current",
            allocation={"current": 1, "new": 1},
            allocation_scheme="independent",
        ),
    )
    with reader:
        return capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))


store = ParquetResultsStore("runs")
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
)
for eid in markets:
    archive.register(
        eid,
        program="checkout-v1",
        setting=eid,
        independence_group=eid,
        protocol_id=f"registry/{eid}/v1",
        registered_at=datetime(2026, 1, 5, tzinfo=UTC),
        planned_control=200,
        planned_treatment=200,
    )
archive.save()
replications = archive.replication_set(
    "checkout-v1",
    metric="revenue",
    model="exchangeable",
    scale="difference",
    selection="outcome_independent",
    inclusion_rule="all four registered markets",
    independence_basis="disjoint assigned accounts and controls",
    model_rationale="the size of the checkout effect can vary across markets",
)

captures = {eid: paired_capture(eid, *effect) for eid, effect in zip(markets, effects, strict=True)}
for eid in markets[:3]:
    archive.add_run(store, captures[eid].save(store).run, paired=captures[eid])
assert synthesize(replications, archive.records(store, replications)).mean.point is None
waiting = archive.corpus(store, "checkout-v1", selection="outcome_independent")
assert waiting.trials[-1].unavailable_reason == "run_not_added"
archive.add_run(store, captures["west"].save(store).run, paired=captures["west"])
archive.save()

records = archive.records(store, replications)
corpus = archive.corpus(store, "checkout-v1", selection="outcome_independent")
pooled = synthesize(replications, records)
assert pooled.method == "exchangeable_equal_weight" and abs(pooled.mean.point - 0.1) < 1e-10
assert pooled.mean.lower is not None and pooled.mean.lower < 0 < pooled.mean.upper
assert [caution.code for caution in pooled.cautions] == ["synthesis.assumptions_defaulted"]
corpus = EvidenceCorpus.from_json(corpus.to_json())
relationship = estimate_trial_relationship(corpus, metrics=metrics)
assert relationship.experiment_ids == markets and relationship.unavailable_reason is None
assert relationship.true_effect_covariance is not None
np.testing.assert_allclose(
    relationship.observed_covariance, np.cov(effects, rowvar=False), atol=1e-9, rtol=0
)
short = EvidenceCorpus(trials=corpus.trials[:3], selection=corpus.selection)
assert (
    estimate_trial_relationship(short, metrics=metrics).unavailable_reason
    == "unresolved_true_effect_covariance"
)

history = []
for record, trial, expected in zip(records, corpus.trials, effects, strict=True):
    by_metric = {row.identity.key.metric: row for row in trial.effects}
    np.testing.assert_allclose(
        [by_metric[m].estimate for m in metrics], expected, atol=1e-9, rtol=0
    )
    revenue = by_metric["revenue"]
    row = ExperimentEffect(
        trial.registration.experiment_id, revenue.estimate, revenue.standard_error
    )
    assert row.experiment_id == record.member.experiment_id
    np.testing.assert_allclose(
        [row.estimate, row.standard_error], [record.y, record.se], atol=1e-9, rtol=0
    )
    history.append(row)
for model in ("normal", "student_t"):
    prior = fit_treatment_effect_prior(history, prior_scale=0.5, effect_distribution=model)
    updated = prior.update(ExperimentEffect("next-market", 0.15, 0.08), threshold=0)
    print(model, updated.probability_above)
```

Until west's run is added, west stays in the replication set and in the corpus
with reason `run_not_added`, and the combined estimate is withheld. `add_run`
resolves it with the original captured run, not a fabricated zero or a new
result fitted to the other studies. The relationship estimate refuses a corpus
with an unavailable trial instead of silently omitting it. If west will never
run (canceled before launch, or registered by mistake), record that once with
`archive.exclude("west", reason="canceled before launch", at=excluded_at)`, a
timezone-aware `excluded_at`, and save: the corpus and every later replication
set leave west out, and each set's `inclusion_rule` names it with its reason and
date. Only an experiment without a recorded run can be excluded. An experiment
whose run was removed had its result seen; excluding it makes the program's
selection `outcome_selected`, so rerun it and add the rerun's run instead.

The paired summaries in `paired_dir` (`paired/` beside `archive.json` unless you
pass another directory) hold per-arm outcome summaries and are the only copy;
the store keeps only their digests. Keep them under the same access controls and
backups as your outcomes, and out of version control by adding this line to
`.gitignore`:

```text
paired/
```

Teammates who open the committed archive pass `paired_dir=` pointing at the
team's access-controlled copy, as in
`ExperimentArchive.open("archive.json", paired_dir=team_copy)`. Synthesis and
priors never read the paired summaries; the corpus does. Keep the summaries of
removed runs too: a program report or `corpus(..., as_of=)` at a cutoff when a
removed run was on record replays its summary.

The estimated average across these four markets is **$0.10 per account**, with
a 95% interval of about −$0.73 to +$0.93. The set does not state how effects
vary between markets, so the interval assumes roughly Normal setting effects
and `pooled.cautions` says so. With three markets and three metrics,
the corrected covariance is unavailable: add comparable experiments or request
fewer metrics. The observed correlation is not the corrected correlation.
Neither establishes that one metric is a valid surrogate for another. A pooled
effect or a prior does not estimate the impact of deploying several changes together.

If `corpus` or `estimate_trial_relationship` refuses:

- `portfolio.archive.missing_entry` for a paired summary: first open the
  archive with `paired_dir=` pointing at your team's access-controlled copy.
  Only if the summary is truly lost, restore it from backup, or rerun
  `capture_joint` on the source data, save the new capture, then call
  `remove_run` and `add_run` the new run with `paired=`.
- `portfolio.joint.replay_mismatch`: the file in `paired_dir` belongs to
  another run or cannot be read. Restore it, or rerun as above.
- `portfolio.corpus.run_mismatch`: as from `records`, the archive's row no
  longer names the stored run. Restore `archive.json` from version control, or
  call `remove_run` and `add_run` with the right run.
- `portfolio.archive.outcome_dependent_exclusion` from `corpus` with
  `selection="outcome_independent"`: the named experiments were excluded after a
  run was removed, so their results were seen. Pass
  `selection="outcome_selected"`; `estimate_trial_relationship` then refuses the
  corpus and `summarize_program` marks its rows invalid. A corpus read with
  `as_of=` no later than the earliest exclusion keeps
  `selection="outcome_independent"`. An exclusion cannot be undone; to add a
  rerun's result, register the rerun under a new experiment ID and add its run,
  and the selection stays `outcome_selected`.
- `portfolio.relationship.trial_ineligible` from `estimate_trial_relationship`
  with reason `run_not_added`: add the experiment's run with `add_run`, or
  `exclude` it if it never ran.

The archive's other refusals are listed under
[results in a store](replication-synthesis.md#results-in-a-store).

## What Increment checks and what you declare

All three workflows check saved experiment and arm identities when capturing
evidence. They cannot tell whether an arm called `new` actually received the
change. For eligible results, the cross-experiment checks differ:

| Compare | `synthesize` | `estimate_trial_relationship` | `summarize_program` |
|---|---|---|---|
| Outcome and unit | Requires matching declared definition and unit; flags different saved hashes | Requires matching metric hashes | Uses metric hashes to compare observations |
| Window | Requires matching declared text; native window changes can trigger a hash caution | Requires matching text and hashes | Uses text and hashes for comparisons |
| Intervention | Requires matching intervention and comparator text | Requires matching intervention class | Compares within intervention class |
| Population | One target for the roster; no per-market population check | Requires matching population text | Compares within population |
| Independence | Requires distinct declared groups and matching randomization unit | Requires distinct declared groups | Reports shared groups; retains the rows |

The program report keeps every registered experiment at the cutoff.
`has_independent_opposite_directions` is true when comparable experiments in
distinct groups support opposite directions; opposite point estimates alone
are not enough. `shared_independence_groups` identifies reused groups.
`not_comparable` and `shared_group` describe a declared `ReplicationComparison`,
not a reason to discard an experiment.

- **Direction:** Use the changed arm as `treatment` throughout. The sign is
  treatment minus control as analyzed, not a sign inferred from favorable direction.
- **Wrong control:** For a typo in the registration, `add_run` refuses with
  `portfolio.corpus.run_mismatch`; correct the registration with
  `register(..., replace=True)`. For a run analyzed with other arms, rerun the
  analysis with the registered arms before `add_run`; until then the experiment
  stays in the set and the corpus as `run_not_added`. Relabeling the
  registration does not repair a reversed comparison.
- **Outcome:** A renamed metric or changed favorable direction can flag an
  equivalent outcome. Gross and net revenue can share a frame metric hash.
  Check source columns, missing values, filters and upstream windows even when
  `cautions == ()`. Equal text and equal hashes do not establish comparability.
- **Priors:** `fit_treatment_effect_prior` takes estimates and standard errors,
  not saved definitions; distinct experiment IDs do not prove independence.
  `fit_prior` compares the declared intervention class, comparison, metric
  definition, unit and window. It does not compare saved metric hashes.

## Bring existing saved runs into an archive

If you kept a catalog of saved runs by hand, as an earlier version of this guide
did, bring each run into an archive once. First create the `history/` directory
and the archive in it with `ExperimentArchive.create("history/archive.json")`,
declare the program with `add_program` as in the first example, and save it; the
code below opens that file.

Register every experiment at once with `register_frame`, from a table with one row per
experiment: an `experiment_id` column and one column per required `register` keyword
(`program`, `setting`, `independence_group` and `registered_at`). `protocol_id` is optional;
without it, no protocol is saved and the set's `Member.protocol_id` is `None`. The
`backfilled`, `registration_available_at`, `rule_id`, `rule_version` and `rule_available_at`
columns are optional keywords too. Use the registry's date as `registered_at` when your
catalog holds it, else the import time. Set `backfilled=True` when you register experiments
whose results already exist (see [Bring past experiments into an
archive](portfolio-decisions.md#bring-past-experiments-into-an-archive)). Backfill accepts pins
and facts dated before registration, but the experiment counts only from its registration.
A CSV file holds times as text, which `register_frame` does not parse, so convert
the column to timezone-aware times first, as the code below does with
`pd.to_datetime(..., utc=True)`. Read the ID and label columns as text, as the
code below does with `dtype=str`: otherwise pandas reads an ID such as `1042` or
a setting such as `2024` as a number, and that row refuses `model.field.type`. A
blank cell is an omitted keyword, so a row without planned counts registers
without them; a pandas integer column with a missing value, which pandas holds as
decimals, imports as whole numbers.

Fill `planned_control` and `planned_treatment` with the number of units each
experiment's plan assigned to each arm when the catalog has them: a summary-table
row's assignment is checked against them, and an experiment contributing a CUPED
estimate needs them equal for a combined interval. A row without them is not
checked unless
[`combine(..., planned_split=...)`](replication-synthesis.md#combine-from-a-summary-table)
gives the planned ratio: the combined result keeps its intervals and names the
experiment in `result.cautions`.

A `methods` column declares the estimate each experiment contributes to replication
synthesis. Each cell holds one mapping of metric name to `Method`, as
`register(..., methods=)` takes it, in a pandas object column or a Polars `pl.Object`
column; build that column in Python, because no catalog export holds `Method` objects. A
null cell leaves every metric of that experiment unadjusted. A run saved before this release
refuses a CUPED declaration at `add_run` (`synthesis.target_mismatch`, reason
`recorded_before_cuped_hash_format`), so a backfill leaves those experiments' `methods` cells
null: each such run then contributes its unadjusted sensitivity estimate when it has one, and
CUPED is declared only for experiments rerun with this release. A run that `add_run` records
with the `portfolio.archive.run_method_mismatch` warning cannot contribute to that metric;
when it cannot be rerun, combine without it with
`combine(..., experiments=[...], inclusion_rule="runs without an unadjusted estimate of this metric")`,
listing the experiments the warnings did not name. Choose each experiment's method by a rule
fixed without looking at estimates, for example the decision method its original analysis
used where the archive can take it; never choose it by comparing an experiment's estimates.
When `add_run` refused a CUPED declaration with reason `recorded_before_cuped_hash_format`,
it recorded nothing, so clear the declaration with
`register(<ID>, replace=True, ..., methods={})` and add the run again.

`register_frame` checks every row before it keeps any, so when a row refuses,
nothing is registered. The refusal carries the first refusing row's code, and its
`field` names the column to correct. Most refusals name the row in `model`, counted
from 0 with its experiment ID, as in
`ExperimentArchive.register_frame[row 2, 'north']`. A repeated ID refuses
`portfolio.archive.duplicate_entry` with `field` set to `experiment_id`, and names the
experiment ID in `name`, not the row. Every row is checked, so the refusal's
`context["rows"]` lists each refusing row in table order, with its `position`
(counted from 0), `experiment_id`, `code` and `field`; correct them all and import
the table again.
To correct experiments already registered, such as adding planned counts the first
import lacked, import a table of their corrected rows with
`register_frame(frame, replace=True)`. Each row restates its experiment's
registration as `register(..., replace=True)` does: a blank cell clears that field,
except that blank `registration_available_at`, rule and `methods` cells keep their
current values. Every row's experiment must already be registered, and a row that
changes more than the availability or rule of an experiment with a recorded run
refuses `portfolio.archive.duplicate_entry` until the run is removed. An import wrong
throughout, such as times shifted by a time zone or a column read into the wrong
keyword, can also be corrected by importing the corrected table into a new archive
file started with `ExperimentArchive.create`.

A catalog that kept each arm's count, mean and standard deviation, or count and
successes for a 0/1 metric, instead of a saved run can be combined without runs:
pass it to `combine(..., summaries=catalog)`, alone or with `store=`, and each
experiment's run is used where it has one. See
[combine from a summary table](replication-synthesis.md#combine-from-a-summary-table)
for the columns and assumptions, and
[why no interval?](replication-synthesis.md#why-no-interval) when the combined
result has none.

Then add the runs, one call per run, because each run is checked and replayed on
its own. Open each catalogued run and check its manifest hash against the one
your catalog kept; this is the one moment that manifest is still needed, and a
mismatch means the store no longer holds the catalogued run. Replay its saved
paired payload with `JointCapture.replay`, then add the run.

Give each run the dates your catalog recorded. Per experiment, oldest run first,
add each run with `pinned_at=` set to when the catalog pinned it, and remove every
run but the last with `remove_run` at the catalog's removal date and note. A pin you leave
undated is dated today, or at the run's save time if that is a few minutes later; it says the
result was not known before then, so a report at any earlier cutoff would leave it out. A pin
falls on or after the run's `committed_at`, the experiment's `registered_at` unless its
registration is backfilled, and the previous run's removal; a removal falls on or after its pin.
No date you give is in the future. A date out of order refuses
`portfolio.event.invalid_chronology`, whose `limit` names the bound it broke; a future date
refuses `model.field.range`.

`saved_runs` finds runs nobody catalogued, and new work pins runs with
`saved_runs` and `ExperimentArchive`, choosing the run its protocol names. The
archive keeps a run's manifest hash outside the store from the moment `add_run`
records it, and `records` and `corpus` reopen the run against it. A listed item's
`manifest_hash` is what the store holds when you list it, so when a catalog has
kept the hash since the run was reported, compare `item.manifest_hash` with the
catalog's before `add_run`, as the code below compares `opened.run.manifest_hash`;
`add_run` then refuses `portfolio.corpus.run_mismatch` if the store changes in
between. A listed run brought in from a catalog takes the catalog's pin as
`pinned_at=`, never `item.committed_at`: `committed_at` is when the run was saved,
not when its result became available to decisions, and is only the earliest pin
`add_run` accepts. A kept payload, such as the `old/{eid}.json` files below, matches
a listed run when `payload["run_manifest_hash"] == item.manifest_hash`, whatever its
file name.

<!-- invisible-code-block: python
import json
from pathlib import Path

kept = json.loads(Path("archive.json").read_text())
fields = ("analysis_spec_hash", "run_id", "manifest_hash", "pinned_at")
catalog = {
    eid: [[*(row["run"][key] for key in fields), None, None]]
    for eid, row in kept["experiments"].items()
}
Path("catalog.json").write_text(json.dumps(catalog))
registry_csv = "experiment_id,program,setting,independence_group,protocol_id,registered_at,planned_control,planned_treatment\n"
for eid in markets:
    registry_csv += f"{eid},checkout-v1,{eid},{eid},registry/{eid}/v1,2026-01-05T00:00:00Z,200,200\n"
Path("registry.csv").write_text(registry_csv)
Path("old").mkdir()
for eid in markets:
    Path(f"old/{eid}.json").write_text(json.dumps(captures[eid].to_payload()))
Path("history").mkdir()
Path("history/archive.json").write_text(json.dumps(kept | {"experiments": {}}))
-->

```python
import json
from pathlib import Path

import pandas as pd

from increment.portfolio import JointCapture

text_columns = (
    "experiment_id",
    "program",
    "setting",
    "independence_group",
    "protocol_id",
    "control",
    "treatment",
)
registry = pd.read_csv("registry.csv", dtype=dict.fromkeys(text_columns, str))
registry["registered_at"] = pd.to_datetime(registry["registered_at"], utc=True)
# ID: runs oldest first, each [spec hash, run ID, manifest, pinned, removed, note]
catalog = json.loads(Path("catalog.json").read_text())
payloads = [json.loads(path.read_text()) for path in Path("old").glob("*.json")]
by_manifest = {payload["run_manifest_hash"]: payload for payload in payloads}
migrated = ExperimentArchive.open("history/archive.json")
migrated.register_frame(registry)
for eid, runs in catalog.items():
    for spec, run_id, manifest, pinned, removed, note in runs:
        opened = store.open_run(eid, spec, run_id)
        if opened.run.manifest_hash != manifest:
            raise ValueError(f"the store no longer holds the catalogued run {run_id}")
        paired = JointCapture.replay(by_manifest[manifest], run=opened)
        pinned_at = datetime.fromisoformat(pinned)
        migrated.add_run(store, opened.run, paired=paired, pinned_at=pinned_at)
        if removed is not None:
            migrated.remove_run(eid, at=datetime.fromisoformat(removed), note=note)
migrated.save()
moved = migrated.corpus(store, "checkout-v1", selection="outcome_independent")
assert moved.to_json() == corpus.to_json()
```

If `register_frame` refuses:

- `model.field.unknown`: a column is neither `experiment_id` nor a `register`
  keyword. Rename a misspelled column, or drop a column the archive does not keep.
- `model.field.missing`: when `model` is `ExperimentArchive.register_frame`, a
  required column is absent; add it. When `model` names a row, that row's cell in
  the `field` column is blank; fill it.
- `model.field.type` naming `registered_at`, `registration_available_at`, `rule_available_at` or
  `enrollment_start`: the time has no time zone. Convert the column with
  `pd.to_datetime(column, utc=True)` when the export's times are UTC, and otherwise with
  `pd.to_datetime(column).dt.tz_localize(zone)`, naming the export's zone. Naming a column that
  holds several values per cell (a struct, list or array column): give one value per cell.
  Naming any other column: the cell's value does not fit the keyword, such as a fractional
  count; correct it.
- `model.field.range` naming `planned_control` or `planned_treatment`: the planned count is
  negative; correct it. Naming `registered_at`, `registration_available_at` or
  `rule_available_at`: the time may be in the future; date it now or earlier, or use the import
  time when its date is unknown. Naming `enrollment_start`: the time has digits finer than a
  microsecond; round it, for example with `column.dt.round("us")`.
- `portfolio.archive.duplicate_entry`: the table repeats an experiment ID or the
  archive already holds it, and the import never replaces an experiment. Remove the
  repeated row, or correct the existing experiment with
  `register(..., replace=True)`.
- `portfolio.archive.missing_entry` naming a `metric`: a key of that row's `methods` cell is
  not a metric of its program, and `action` names the experiment. Correct the key, or add the
  metric to the program with `add_program(..., replace=True)`.
- `portfolio.archive.missing_entry` with `field` set to `program`: `model` names the
  row that uses it. Declare the program with `add_program` first, or correct its name.
- `synthesis.target_mismatch`: the row's `control` or `treatment`, named in `field`,
  makes its control and treatment the same arm; correct that cell.
- Any other code is the refusal `register` gives for that row's values; see
  [results in a store](replication-synthesis.md#results-in-a-store). Its `model` or
  `experiment_id` names the row's experiment.

[`ExperimentArchive.program_report`](learn-across-experiments.md) reports an
intervention class from the runs, removals and exclusions on record at its cutoff,
and the archive's `fit_prior`, `evaluate_prior` and `update_prior` read each
phase's runs at its deadline
([historical prior](priors-and-decisions.md#check-a-frozen-prior-on-later-experiments)).

## Choose the next question

- [Report a program's track record](track-record.md): its average effect, the
  next similar experiment and its win count, in one call.
- [Combine independent replications](replication-synthesis.md) for model assumptions,
  intervals and leave-one-experiment-out estimates.
- [Learn and update a historical prior](priors-and-decisions.md#historical-evidence-predict-the-next-true-effect).
  Normal is the default; Student-t is optional. Neither needs a holdout cohort.
- [Compare effects across experiments](portfolio-tradeoffs.md#compare-effects-across-experiments)
  for multimetric relationships and their covariance requirements.
- [Join decisions with original estimates](learn-across-experiments.md) at a cutoff
  with `program_report`, from the runs on record then.
