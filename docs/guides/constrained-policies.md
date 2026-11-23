# Compare trial policies under benefit, harm, and capacity limits

Use `evaluate_constrained_policy` to choose one binary policy from a fixed list and check whether it meets all your requirements on separate trial data. A policy assigns treatment or control using information available before exposure. The policy's action is not the participant's randomized assignment or their observed outcome.

## 1. Split the trial and lock the comparison

Split independent randomized units into discovery and assessment cohorts before reading outcomes or training a policy. Keep a record of both unit rosters. You can use discovery data to propose policies. Before opening assessment outcomes, record the baseline, the full ordered candidate list, the cohort IDs, and the outcome definitions and limits. The list order breaks ties. Apply the same frozen policies in both cohorts; don't re-fit them or reassign their treatment sets on assessment.

Supply one row per randomized unit, with its actual assignment, known treatment probability, actions under the baseline and each candidate, and complete outcomes measured over the same fixed window. Supply the candidate and harm columns in their registered order. The evaluator checks the IDs and column order; it cannot tell whether you registered the comparison before opening the outcomes.

## 2. Register limits and run the comparison

Set a minimum incremental benefit, the maximum tolerated deterioration in each harm outcome, an incremental cost ceiling, and an **absolute** maximum treated fraction. If higher health scores are better, a health margin of `0.75` allows a decrease of up to `0.75`. If lower complaint counts are better, use `direction="lower_is_better"` to allow an increase up to the registered margin.

For known costs, provide `(cost_under_control, cost_under_treatment)` for each unit. For costs you measured after assignment, use `cost_mode="measured"` and provide the single observed value instead. Either way the limit applies to the change from baseline, not the policy's total cost.

This example uses two equally represented groups and a baseline that never treats. A treats only group 0; B treats only group 1. The rows illustrate one balanced realization of independent Bernoulli assignment.

```python
from increment.estimators import (
    ConstrainedPolicyPlan,
    PolicyCohort,
    PolicyHarmMargin,
    PolicyRow,
    evaluate_constrained_policy,
)

plan = ConstrainedPolicyPlan(
    discovery_id="discovery",
    assessment_id="assessment",
    baseline_id="treat-none",
    candidate_ids=("A", "B"),
    harm_margins=(PolicyHarmMargin(name="health", margin=0.75),),
    min_benefit=0.0,
    max_incremental_cost=20.0,
    max_treated_fraction=0.65,
    cost_mode="known",
    alpha=0.05,
)


def cohort(cohort_id):
    rows = []
    for group in (0, 1):
        for i in range(40):
            for assigned in (False, True):
                health = -2.0 if group == 0 else (0.25 if i % 2 else -0.25)
                rows.append(
                    PolicyRow(
                        unit_id=f"{cohort_id}-{group}-{i}-{assigned}",
                        assigned_treatment=assigned,
                        treatment_probability=0.5,
                        baseline_action=False,
                        candidate_actions=(group == 0, group == 1),
                        benefit=(4.0, 1.0)[group] if assigned else 0.0,
                        harms=(health if assigned else 0.0,),
                        cost=(100.0, 120.0),
                    )
                )
    return PolicyCohort(
        cohort_id=cohort_id,
        baseline_id=plan.baseline_id,
        candidate_ids=plan.candidate_ids,
        harm_names=("health",),
        rows=tuple(rows),
    )


result = evaluate_constrained_policy(cohort("discovery"), cohort("assessment"), plan=plan)
print(result.selected_policy, result.certified)  # B True
```

A's discovery benefit is larger, but its estimated health change of −1 is below the allowed −0.75. B is selected and independently assessed. B treats half the population in this example, and its estimated cost is 10 more per unit than the baseline, not 110 more. A cap of 0.4 would rule out both at discovery and retain the baseline without assessment.

## 3. Read the assessment without reopening selection

Check `result.certified` and, if false, `result.reason`. If no discovery candidate meets all point limits, the result retains the baseline; this does not certify the baseline. Otherwise `result.selected_policy` identifies the same candidate even if its assessment fails. Don't try the runner-up on the same assessment cohort.

`result.assessment` reports estimates, the bound used for each limit, and why any bound was unavailable. Benefit uses a lower bound, harm uses the bound in its registered direction, and cost and capacity use upper bounds. A bound exactly on its limit does not clear it. Assess the compound claim only when **every** bound clears. Each bound uses the registered one-sided `alpha`; this tests the single claim that all requirements hold, not a set of simultaneous confidence statements.

Benefit, harm and measured cost compare the two policies on the same trial rows, weighting observed outcomes by the known probability of their actual assignment. Bounds for these changes and for paired known cost changes use a normal approximation to the mean. Capacity uses a conservative bound for independent binary actions (Hoeffding's inequality), which still allows uncertainty when all sampled actions are the same. The approximation needs a representative assessment sample, finite score variance, and enough relevant assignments for the average to be approximately normal. A few highly weighted rows can make the approximation unreliable even with a large total sample.

Discovery requires both observed assignments for each observed direction in which a candidate differs from baseline. Assessment needs at least two of each in each observed disagreement direction for a measured outcome bound. No disagreement or zero estimated variance does not establish a measured outcome bound. Known costs do not need randomized outcomes to compute their paired difference, but still need estimated population variation for this approximate bound.

The method applies to independent, fixed-horizon Bernoulli trials in the trial population. It does not handle missing outcomes, clustered or repeated units, ratio outcomes, covariate adjustment, winsorization, or repeated looks. It does not fit or serve policies or evaluate logged deployment trajectories.
