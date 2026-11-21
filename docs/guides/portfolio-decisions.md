# Count declared wins and observed launches

Use `summarize_decisions` to answer two different questions by a cutoff: how many eligible experiments were declared winners, and how many actually launched? Start from your **complete eligible experiment list**, not from the results you've received or the features you've shipped.

## Build a report

Use the organization's registration, decision and deployment records. For each record, distinguish when it happened from when it was first available. Use times with a UTC offset. The cutoff includes observations available at that instant.

```python
from datetime import UTC, datetime

from increment.portfolio import (
    DeploymentEvent,
    ExperimentStop,
    PortfolioExperiment,
    TerminalDecision,
    summarize_decisions,
)


def at(day):
    return datetime(2026, 1, day, tzinfo=UTC)


registration = dict(
    intervention_class="checkout",
    registered_at=at(1),
    registration_available_at=at(1),
    rule_id="checkout-decision",
    rule_version="1",
)
rule = dict(
    occurred_at=at(3),
    available_at=at(3),
    rule_id="checkout-decision",
    rule_version="1",
)
roster = (
    PortfolioExperiment(
        experiment_id="express-checkout",
        decisions=(TerminalDecision(outcome="win", **rule),),
        **registration,
    ),
    PortfolioExperiment(
        experiment_id="payment-copy",
        decisions=(TerminalDecision(outcome="loss", **rule),),
        deployments=(DeploymentEvent(occurred_at=at(4), available_at=at(4), launched=True),),
        **registration,
    ),
    PortfolioExperiment(
        experiment_id="saved-address",
        decisions=(TerminalDecision(outcome="inconclusive", **rule),),
        **registration,
    ),
    PortfolioExperiment(
        experiment_id="delivery-preview",
        stops=(ExperimentStop(occurred_at=at(2), available_at=at(2), reason="cancelled"),),
        **registration,
    ),
    PortfolioExperiment(experiment_id="discount-entry", **registration),
)
report = summarize_decisions(roster, as_of=at(4))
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

There is one declared winner among five eligible experiments. Three have a final declaration (`win`, `loss`, or `inconclusive`). The stopped and missing experiments stay in the first denominator, not the second. A zero denominator gives `None` and a reason, not a zero win rate. Neither fraction estimates how often a new idea truly works.

Only `payment-copy` has a launch observation in this example. Unknown deployment does not mean “not launched.” To confirm no launch through the cutoff, supply `DeploymentEvent(launched=False, ...)` from a source that covers that instant; an older confirmation is retained in the row but leaves deployment unknown. A documented `IntegrityFinding` appears once it is available and does not rewrite the original declaration.

Inspect the experiment-level facts in `report.rows`. To save the report locally, write `report.model_dump_json(indent=2)` to a file. Save your source records separately to recompute the report at another cutoff.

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

## Compare measured trade-offs

With `observed_frontier`, compare two mean effects for the same assigned
population after the experiment finishes. Use a whole-window, fixed-time
readout without variance reduction or winsorization, with units randomized
independently of any cluster and with one or two alternatives to the control.

You can use a native result from definitions, a unit-day artifact, a unit
summary, a unit panel, or saved moments that retain those mean effects and
their assigned population. Switchback contrasts compare a different design
and cannot be used here. The example uses `from_frame(shape="summary")`.

```python
import pyarrow as pa

from increment import MetricSpec, Randomized, from_frame, run
from increment.portfolio import FrontierGuardrail, FrontierObjective, observed_frontier

frame = pa.table(
    {
        "unit": [f"unit-{i}" for i in range(12)],
        "arm": ["current"] * 4 + ["express"] * 4 + ["economy"] * 4,
        "orders": [10, 11, 10, 11, 12, 13, 12, 13, 11, 12, 11, 12],
        "latency": [60, 62, 60, 62, 57, 59, 57, 59, 56, 58, 56, 58],
    }
)
experiment, reader = from_frame(
    frame,
    shape="summary",
    unit="unit",
    group="arm",
    design=Randomized(
        control_group="current",
        allocation={"current": 1 / 3, "express": 1 / 3, "economy": 1 / 3},
        allocation_scheme="independent",
    ),
    metrics=[MetricSpec(name="orders"), MetricSpec(name="latency")],
)
tradeoffs = observed_frontier(
    run(experiment, reader),
    objectives=(
        FrontierObjective(metric="orders", direction="increase"),
        FrontierObjective(metric="latency", direction="decrease", unit="ms"),
    ),
    guardrails=(FrontierGuardrail(metric="latency", bound=-3),),
)
print(", ".join(sorted(option.arm for option in tradeoffs.options if option.nondominated)))
print(tradeoffs.probability_reason_code)
```

<!-- output -->
```text
economy, express
joint_evidence_missing
```

The effects are measured differences from `current`, whose effects are zero.
The guardrail accepts latency changes of −3 ms or lower, including exactly
−3 ms. Both alternatives satisfy it. Neither is at least as good on both
metrics and better on at least one: `express` gained more orders, but `economy`
reduced latency more.

If the row covers only units with recorded outcomes, the report shows the
estimate and its `population` note but does not use it to determine
feasibility or dominance for all assigned units. An estimate still qualifies
if its observed counts match the enrollment counts for both arms. If the
run does not retain enough counts to verify that match, the restriction stays.

If a missing effect prevents the comparison, its value and the unresolved
status stay `None`. Inspect the affected point's `reason` for the error code
and context. An option that did not satisfy the bound is separate from one
whose measured feasibility is unknown. The report describes measured
trade-offs: it does not give probabilities, control errors for picking an arm,
or recommend what to ship.

### Save a paired capture

`capture_joint` checks that both outcomes cover the same assigned units as
the ordinary run and agree with its additive estimates and standard errors.
It retains covariance between the outcomes and between alternatives that
share a control. Missing pairs are not treated as independent.
The paired payload contains arm-level summaries, not individual outcome pairs.
Two-unit arms can be compared locally, but cannot be exported as portable
paired statistics. Treat larger paired summaries as sensitive data too.

Use `from_definitions` or `from_frame(shape="summary")` with a declared
independent allocation and a registration with two unadjusted mean metrics
over the same window, with no clusters or repeated monitoring. If the current
registration includes other decision metrics, declare a separate analysis
for the two outcomes instead of dropping registered decisions. Saved
moments do not retain pairing, even if both marginal results are present.
Ratios, CUPED, winsorization and segmented results need a different paired
calculation. Decision roles keep their original meaning: this report uses
raw sampling effects, not posterior estimates or a multiplicity adjustment.

```python
from tempfile import TemporaryDirectory

from increment.portfolio import JointCapture, JointProtocol, capture_joint
from increment.store import ParquetResultsStore

paired = capture_joint(experiment, reader, protocol=JointProtocol(metrics=("orders", "latency")))
payload = paired.to_payload()
with TemporaryDirectory() as directory:
    store = ParquetResultsStore(directory)
    recorded = paired.save(store).run
    expected = store.open_run(recorded.experiment_id, recorded.analysis_spec_hash, recorded.run_id)
    verified = JointCapture.replay(payload, run=expected)
```

In production, keep the expected run's three identifiers in the decision
record. Open that run from the record, not from identifiers supplied by the
paired payload. Both results stores can save the run. Pass `decision_log=log`
to `save` to log registered family decisions against the saved run. Protect
access to the trusted store and the original run's identifiers.

### Request joint probabilities

Pass the verified capture to `frontier` with the same objectives and bounds.
You can also pass an ordinary run; it keeps the measured comparison and
reports `joint_evidence_missing`.

```python
from increment.portfolio import frontier

forecast = frontier(verified, objectives=tradeoffs.objectives, guardrails=tradeoffs.guardrails)
print(forecast.probability_reason_code)
```

<!-- output -->
```text
planned_enrollment_missing
```

For a forecast, record `planned_counts` by arm and set
`approximately_normal=True` in `JointProtocol` only when a joint normal
approximation with similar outcome variability across arms is credible.
Every arm needs at least 200 planned **and** observed units. Qualification
is limited to validated profiles: 200 or 1,000 observed units per alternative,
with the control equal in size or four times larger, and the same planned
allocation ratio. A bound can be absent, zero, or one typical standard error
in the better direction. For the last case, record `planning_standard_errors`
in metric order, in the original units and from before the readout.
Choose objectives, directions and any bound before reading the effects.

The initial validation qualified 11 of 24 shapes. No shape with a bound one
typical standard error above the status quo qualified. A zero bound
qualified only with one alternative. Results outside these shapes still
show the measured comparison.

`probability_feasible_and_nondominated` is the probability of **both** events,
not the chance of being undominated conditional on feasibility. The report
records the simulation method, draw count, seed, maximum Monte Carlo standard
error, and validation receipt. Monte Carlo error does not account for a poor
normal approximation. These probabilities are not confidence levels or a
recommendation to ship. Outside the validated profiles the report retains the
measured trade-offs and gives the reason the probabilities are absent.
