# Estimate an experiment effect for a new population

If a trial enrolled a different mix of users from the population you care about, estimate the treatment effect in each prespecified group and average those effects using the target population's mix. This is useful only if the effect within each group transfers from the trial to the target.

## Supply trial outcomes and a separate target sample

Use the same pre-treatment group definitions in the trial and target sample. Choose the groups before seeing results. The trial needs independent assignments with one known treatment probability per group; that probability can differ between groups. Supply a separate simple random sample of the target population. You need its group labels, not its outcomes.

```python
from increment.estimators import SourceUnit, TargetUnit, TransportDesign, transport_effect

trial = [
    SourceUnit("a1", "new", False, 9),
    SourceUnit("a2", "new", False, 11),
    SourceUnit("a3", "new", True, 13),
    SourceUnit("a4", "new", True, 15),
    SourceUnit("b1", "returning", False, 10),
    SourceUnit("b2", "returning", False, 10),
    SourceUnit("b3", "returning", True, 10),
    SourceUnit("b4", "returning", True, 10),
]
target = [TargetUnit(f"target-{i}", "new" if i < 25 else "returning") for i in range(100)]
design = TransportDesign(
    "next-month visitors", "visitor-sample-v1", (("new", 0.25), ("returning", 0.75))
)
result = transport_effect(trial, target, design=design)
print(result.effect)  # 1.0
```

The trial estimates an effect of 4 for new visitors and 0 for returning visitors. The target sample is 25% new, so the estimated target effect is 1 outcome unit. The interval includes uncertainty in both the trial effects and the estimated target mix. `result.strata` shows the observed counts and contribution from each group.

If a group occurs in the target but not the trial, the method does not extrapolate. It also refuses groups where assignment ruled out one arm, or fewer than two trial units were observed in either arm. A group not observed in the target contributes no weight; a small sample can miss groups present in the population.

This standalone method takes assigned trial outcomes and independent target rows. It gives an approximate interval for an additive mean, not coverage for every sample or proof that the effect transfers. It does not apply to fixed target rosters, clustered designs, CUPED, ratios, winsorization, repeated looks or separate multiplicity decisions. The pre-treatment groups are used for weighting, not to select a subgroup after looking at effects.
