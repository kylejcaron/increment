# Check experiments that ran together

To explore whether another experiment changed your experiment's effect, connect
your saved definitions and original shared history once. Then use
`prepare_interactions` with each ordinary definitions reader and pass the
attachment to `prepare_dashboard`. You do not write a launch claim or assemble
pair-specific outcomes for this route.

## Prepare interaction reports from shared history

Keep the four original history tables: eligibility, assignment decisions,
deliveries, and allocator configuration archives. Keep off assignments,
declined gates, and eligibility decisions made before assignment—not just
successful exposures or clicks. Increment derives outcomes from the existing
metric definitions and raw fact tables. Absence from an exposure log cannot
identify a control or reconstruct an eligibility decision.

Follow the [complete DuckDB setup and preparation example](../reference/overlap-warehouse.md#prepare-reports-from-shared-history).
It reuses one history mapping for four experiment dashboards and requests an
explicit four-experiment comparison from those same records. The automatic
route supports local, file-backed, read-only DuckDB, independent binary
experiments, a fixed analysis date, and compatible mean or conversion metrics.
It does not automatically search arbitrary subsets or support every warehouse.

These reports are exploratory. Choose the configured experiments, metrics,
and any three-to-five-experiment sets without looking at their analyzed
outcomes. The correction protects comparisons across all configured focal
views, not only the dashboard currently open. Coverage describes the
configured experiments; it does not certify that you found every experiment
elsewhere in your organization. See
[family sizes and intervals](../reference/dashboard-output.md#interaction-family-and-intervals).

Missing original history remains explicit. To recover at the same cutoff,
restore the original records, preserve their timestamps and archived bytes,
and prepare again with the same definitions, mapping, cutoff, and requested
sets. Update completeness declarations only when the producer can certify
them. Never invent controls or replace original decisions with later outcomes.
A new cutoff is a new look, not a refresh of the same analysis.

## Analyze a registered two-experiment launch

Use the manual `increment.overlap` tools below when you registered launch
criteria or need to replay an existing archive. “Should we launch both?” and
“Should we add B when A is already on?” can have different answers. These
tools remain separate from automatic exploratory preparation and accept
supported frame or warehouse captures.

## See why the launch decisions differ

From the repository root, run the synthetic checkout-and-promotion example:

```sh
uv run python examples/overlap.py tests/fixtures/overlap/sdk_config.json
```

Launching both clears the preset criteria and gains about **2 orders per account** versus launching neither. Adding B when A is already on does not meet the benefit criterion: the estimated effect is **−2 orders per account** and the adjusted interval lies below zero. A second example with three accounts reports `insufficient_evidence`. Both examples use synthetic data.

The result labels `00`, `10`, `01`, and `11` mean neither treatment, A only, B only, and both.

| Question | Result row | Comparison |
|---|---|---|
| Launch both rather than neither? | `joint_launch` | `11 − 00` |
| Add B when A is already on? | `b_given_a_on` | `11 − 10` |
| Does B's effect change when A is on? | `interaction` | `(11 − 10) − (01 − 00)` |

The interaction describes how B's effect changes with A. It does not say whether either launch meets its criteria.

## Check which units belong in the analysis

The experiments must share one enrollment period. Analyze only units that met both eligibility rules **before either assignment** and were randomized in both experiments. That may be fewer units than were eligible for both: a gate decline or missing decision is not a control assignment. Experiments in the same mutually exclusive assignment layer cannot enroll a unit in both and do not qualify.

`analyze_overlap` compares absolute means or binary rates on independent units. Assignment probabilities can differ between experiments or arms, but must stay fixed. Do not use it for more than two experiments, multi-arm or dependent assignments, clusters or blocks, relative lift or ratios, covariate adjustment, winsorization, or subgroup comparisons. Do not use these intervals to decide when to stop early.

## Prepare the plan and inputs

Read the original assignment configuration files as bytes. Pass those bytes, both target keys and experiment IDs, and their off/on labels to `sdk_overlap_plan`. Do not use dictionaries re-exported from the files. The archive supplies assignment rules, versions, and probabilities. You supply the eligibility rules, proof of when you applied them, and the registered dates, metrics, and launch criteria. If you use another randomizer, supply an `OverlapLaw`, `OverlapFactor` definitions, and records that establish independent assignment.

| Input | What to keep |
|---|---|
| Roster | Stable text IDs, entry times, both eligibility answers and when each was fixed. Include units that received neither treatment. |
| Assignments | The actual first decision for each eligible target, including off assignments and gate declines. Use `sdk_overlap_decision` for saved SDK decisions; do not reconstruct missing rows. |
| Deliveries | Event IDs and times, even if delivery disagreed with assignment. Delivery can start at the shared start time, but must follow both eligibility checks. Only events inside the measurement window count toward delivery summaries. |
| Outcomes | One finalized value per assigned unit and registered metric for the same window. Record a measured zero as zero, not as missing. |

Record the source versions and dates covered in `OverlapFeed` and `OverlapCapture`. For dataframes, pass materialized inputs from the same snapshot to `capture_overlap_frame`; a dataframe cannot verify where it came from. For DuckDB, follow the [warehouse capture steps](../reference/overlap-warehouse.md). You can also [reload saved evidence for the same plan](../reference/saved-formats.md#overlap-evidence-and-results). Exposure logs or separate experiment summaries alone are not enough.

New captures retain exact first sums in format 2, preserving small signed
effects before cell means are rounded for display. Saved format-1 evidence
keeps its original precision and digest when read. To obtain corrected numbers,
recapture the original rows with the original plan and cutoff rather than
changing an old document's format.

## Read the result

Pass the captured evidence to `analyze_overlap`, not the single-experiment `run` builders. Effects use the metric's original units per assigned unit: for a binary metric, `0.01` is one percentage point. The result also shows A's corresponding comparisons and each experiment's average effect under the other's **planned** assignment probabilities, not the observed split.

Register the metric and comparison pairs that can drive decisions before looking at outcomes. The Welch intervals are approximate, even after adjusting for all registered claims (Bonferroni). An unavailable result still counts in that adjustment.

- `criteria_met`: Every registered primary benefit and guardrail **for launching both** passed.
- `not_met`: The required results were available, but at least one did not pass. This does not necessarily mean harm.
- `insufficient_evidence`: A required result was unavailable or had too little data, or delivery disagreed with assignment. If delivery disagreed, estimates still describe what happened under the original assignments, not what a rollout as planned would do.
- `not_requested`: No primary claim was registered for launching both.

Check `delivery_counts` separately. If there were no delivery events in a covered
window, the result still estimates the effect of assignment. It does not show
that treatment was delivered as planned. An input with unverified delivery
coverage cannot stand in for that covered, empty log.

A benefit passes when the whole interval favors treatment. For a guardrail where lower is better, the upper bound must be below the allowed increase. Where higher is better, the lower bound must be above the negative of the allowed decrease. A bound exactly on the threshold is inconclusive.

Secondary results cannot make up for a failed or unavailable criterion. A required group needs at least 30 assigned units; for a binary outcome it also needs at least 10 successes and 10 failures. An interval may be shown below those limits, but cannot support a decision. Missing, pending, or empty groups yield no estimate for comparisons that need them. A group with one outcome or identical outcomes yields no interval for those comparisons.

## Check missing data in dashboard interaction reports

Health links missing outcomes in a completed feed to the affected experiment pair
and metric. Only comparisons that need that missing group become unavailable.
The warning does not by itself invalidate the main experiment result.

Pending outcomes, empty or small groups, and inconclusive intervals belong in the
comparison details, not in Health. Look in Explore for interaction estimates,
even when Health has no data warnings.

## Plan for detecting an interaction before launch

Use `simulate_overlap` before starting to ask: if B's effect changes by an amount that matters when A is on, how often will this design detect it? Supply the expected number of accounts **randomized in both experiments**, not the sum of two enrollment forecasts or the number merely eligible for both.

From the repository root, compare two forecasts for the same checkout-and-promotion pair:

```sh
uv run python examples/overlap_power.py
```

The example registers one two-sided interaction claim for orders per account. The four dataframes describe outcomes for neither treatment, A only, B only, and both. Each is a hypothetical distribution with four equally likely account outcomes and the same spread. Their means are 10, 11, 13, and 12, respectively: B adds 3 orders without A but only 1 with A, an interaction of −2 orders per account. Each simulation draws new group sizes using the planned assignment probabilities and samples account outcomes with replacement within each group. With multiple metrics, keep each account's metrics together in one row. Use samples that reflect the registered measurement window and metric definitions; the simulation assumes complete outcomes and delivery as planned.

A and B independently treat 20% and 10% of jointly enrolled accounts, so only 2% are expected to get both. At **1,200** accounts, expect 24 in that group, below the 30-account minimum for a decision. Only 264 of 2,000 runs were ready to test the interaction, and 136 detected it. The estimated detection chance is **6.8%** (136 out of **all 2,000** runs, not just the 264 ready ones). At **4,000** accounts, expect 80 in the both-on group. All 2,000 runs were ready, and **91.3%** detected the same interaction.

If you need to know whether B works differently with A before choosing a rollout sequence, plan for more joint enrollment before starting or don't rely on this design to settle the choice. A run that doesn't detect an interaction doesn't show that B works the same with and without A.

The 95% Monte Carlo intervals describe uncertainty from the finite number of simulated runs, not whether the assumed outcomes or effect reflect real traffic. Power here means the chance of detecting the assumed nonzero interaction. If you instead assume exactly zero interaction, detections estimate the false-detection rate. This example does not request joint launch criteria; if you register them, check the chance of meeting them separately from the chance of detecting an interaction.

Read the joint launch rate only when `joint_criteria_requested` is true. A zero
rate then means none of the draws met the criteria. Without a primary joint
launch claim, the simulation did not assess that question.

This is planning for one specified pair, not for discovery across a larger set of pairs. Correcting for multiple comparisons limits false detections; it cannot make up for small groups. The pair simulation does not estimate power for a discovery scan.
