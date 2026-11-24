# Reuse saved experiments across analyses

Use the same original results for three different questions:

| Question | API | Inputs it retains |
|---|---|---|
| What effect do independent replications share? | `increment.synthesis` | The declared experiment roster and each sampling estimate. |
| How do measured effects vary together across experiments? | `increment.portfolio.EvidenceCorpus` | Original result identities and, when captured, joint covariance. |
| What prior should I use for a new comparable experiment? | `increment.historical_prior` | Original estimates and their sampling standard errors. |

These formats serve different questions. They do not automatically reconcile
registrations. Use one experiment inventory for IDs, metric definitions,
measurement windows, arm labels and independence groups. A shared label does
not establish independence: shared users or controls need a different analysis.

## Capture once, then reuse the original results

Four markets independently randomized eligible checkout accounts. Revenue is a
seven-day difference in dollars per assigned account: `new` minus `current`,
not percentage lift. Each market has its own accounts and control group.
Different account IDs help keep them separate; IDs alone don't prove independence.

Register all four markets before looking at their results. Save each paired
summary separately from the run, with the same access controls as the outcomes.
Keep the run's exact location and expected manifest hash in a trusted catalog,
independent of the summary. The run alone suffices for revenue synthesis and
prior history, but not for recovering cross-metric covariance.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from increment import MetricSpec, Randomized, from_frame
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior
from increment.portfolio import (
    EvidenceCorpus,
    JointCapture,
    JointProtocol,
    TrialEvidence,
    TrialRegistration,
    capture_joint,
    estimate_trial_relationship,
)
from increment.results import AnalysisEnvelope
from increment.store import ParquetResultsStore
from increment.synthesis import Member, Replication, ReplicationSet, capture, synthesize

metrics = ("revenue", "latency", "sessions")
window = "first seven days after assignment"
population = "eligible checkout accounts"
markets = ("east", "north", "south", "west")
effects = ((0.6, -0.2, 0.1), (-0.4, 0.5, 0.3), (0.5, 0.4, -0.3), (-0.3, -0.5, -0.2))
roster = ReplicationSet(
    members=tuple(
        Member(
            experiment_id=eid,
            metric="revenue",
            control="current",
            treatment="new",
            setting=eid,
            independence_group=eid,
            protocol_id=f"registry/{eid}/v1",
            intervention="new checkout",
            comparator="current checkout",
            metric_definition="seven-day revenue per assigned account v1",
            metric_unit="USD",
            observation_window=window,
            randomization_unit="account",
            fixed_terminal=True,
            independent_units=True,
            untransformed=True,
            finite_variance=True,
            positive_ratio_scale=True,
            planned_n_control=200,
            planned_n_treat=200,
        )
        for eid in markets
    ),
    model="exchangeable",
    scale="difference",
    target_settings=population,
    inclusion_rule="all four registered markets",
    selection="outcome_independent",
    dependence="independent",
    independence_basis="disjoint assigned accounts and controls",
    model_rationale="the size of the checkout effect can vary across markets",
)


def save_markets(root, roster):
    store = ParquetResultsStore(root / "runs")
    catalog = {}
    for member, (revenue, latency, sessions) in zip(roster.members, effects, strict=True):
        eid = member.experiment_id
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
            paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=metrics))
        saved = paired.save(store).run
        (root / f"{eid}.json").write_text(json.dumps(paired.to_payload()))
        catalog[eid] = [saved.analysis_spec_hash, saved.run_id, saved.manifest_hash]
    (root / "partial.json").write_text(json.dumps(dict(list(catalog.items())[:-1])))
    (root / "complete.json").write_text(json.dumps(catalog))


def replay(root, catalog_path, roster):
    store = ParquetResultsStore(root / "runs")
    catalog = json.loads(catalog_path.read_text())
    records, trials = [], []
    for member in roster.members:
        eid = member.experiment_id
        entry = catalog.get(eid)
        registration = TrialRegistration(
            experiment_id=eid,
            expected_manifest=entry[2] if entry is not None else None,
            definition_version="checkout-v1",
            intervention_class="checkout",
            population=population,
            observation_window=member.observation_window,
            independence_group=member.independence_group,
            control=member.control,
            treatment=member.treatment,
        )
        if entry is None:
            reason = "terminal_not_saved"
            records.append(Replication.missing(member, scale="difference", reason=reason))
            trials.append(TrialEvidence(registration=registration, unavailable_reason=reason))
            continue
        spec, run_id, expected = entry
        opened = store.open_run(eid, spec, run_id)
        if opened.run.manifest_hash != expected:
            raise ValueError(f"Unexpected saved run for {eid}")
        restored = JointCapture.replay(json.loads((root / f"{eid}.json").read_text()), run=opened)
        trials.append(TrialEvidence.capture(registration, opened.run, joint=restored))
        records.append(
            capture(
                member, AnalysisEnvelope(opened.run.cells, opened.run.metadata), scale="difference"
            )
        )
    return records, EvidenceCorpus(trials=tuple(trials), selection="outcome_independent")


with TemporaryDirectory() as directory:
    root = Path(directory)
    save_markets(root, roster)
    waiting, _ = replay(root, root / "partial.json", roster)
    assert synthesize(roster, waiting).mean.point is None
    records, corpus = replay(root, root / "complete.json", roster)

pooled = synthesize(roster, records)
assert pooled.method == "exchangeable_equal_weight" and abs(pooled.mean.point - 0.1) < 1e-10
assert pooled.mean.lower is None and pooled.cautions == ()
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

The missing record keeps the last experiment in the roster and withholds the
combined estimate. Recovery uses its original captured record, not a fabricated
zero or a new result fitted to the other studies. If the run itself is missing,
keep a `TrialEvidence` entry with `unavailable_reason` in the corpus as well;
replace that entry when the correctly pinned run arrives. Do not silently omit
it from a relationship estimate.

The estimated average across these four markets is **$0.10 per account**; this
roster does not qualify for an interval. With three markets and three metrics,
the corrected covariance is unavailable: add comparable experiments or request
fewer metrics. The observed correlation is not the corrected correlation.
Neither establishes that one metric is a valid surrogate for another. A pooled
effect or a prior does not estimate the impact of deploying several changes together.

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
- **Wrong control:** Keep the experiment in the roster. Use `Replication.missing`
  and a `TrialEvidence` with `unavailable_reason` until a correctly analyzed run
  can replace it. Relabeling the registration does not repair a reversed comparison.
- **Outcome:** A renamed metric or changed favorable direction can flag an
  equivalent outcome. Gross and net revenue can share a frame metric hash.
  Check source columns, missing values, filters and upstream windows even when
  `cautions == ()`. Equal text and equal hashes do not establish comparability.
- **Priors:** `fit_treatment_effect_prior` takes estimates and standard errors,
  not saved definitions; distinct experiment IDs do not prove independence.
  `fit_prior` compares the declared intervention class, comparison, metric
  definition, unit and window. It does not compare saved metric hashes.

## Choose the next question

- [Combine independent replications](replication-synthesis.md) for model assumptions,
  intervals and leave-one-experiment-out estimates.
- [Learn and update a historical prior](priors-and-decisions.md#historical-evidence-predict-the-next-true-effect).
  Normal is the default; Student-t is optional. Neither needs a holdout cohort.
- [Compare effects across experiments](portfolio-tradeoffs.md#compare-effects-across-experiments)
  for multimetric relationships and their covariance requirements.
- [Join decisions with original estimates](learn-across-experiments.md) using dated
  archive availability. A corpus note alone does not establish when a result was known.
