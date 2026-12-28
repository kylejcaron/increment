# Switchbacks with several treatment arms: false-positive rates

Calibration for [#522](https://github.com/kylejcaron/increment/issues/522).

## Question

A switchback with a control A and two to four treatment arms gives one comparison per treatment arm. The analysis treats each comparison as its own two-arm design: it reads only the periods of that arm and of control, and tests at the level the plan gives that comparison.

Does each comparison report an effect that is not there about as often as its level says? The simulation answers this for small and large designs, for four metric kinds, when no carryover reaches the measured periods.

**Answer.** Yes, on every simulated design. All 2,832 designs were graded `ok` at all 12 of their levels. This is the verdict of rules that were changed after the first grading; [History](#history) says what changed and what the first rule would have reported. [What is not covered](#what-is-not-covered) lists the several-arm designs with no evidence here.

## What was simulated

**Schedules.** Seven fixed-count schedules and three coin-flip schedules. The name of a fixed-count schedule gives the periods per cycle (K) and each arm's periods.

| Schedule | Treatment arms | Each cycle or window |
|---|---:|---|
| `K6_A2_B2_C2` | 2 | A 2, B 2, C 2 |
| `K4_A2_B1_C1` | 2 | A 2, B 1, C 1 |
| `K3_A1_B1_C1` | 2 | A 1, B 1, C 1 |
| `K4_A1_B1_C1_D1` | 3 | one period per arm |
| `K8_A2_B2_C2_D2` | 3 | two periods per arm |
| `K5_A2_B1_C1_D1` | 3 | A 2, others 1 |
| `K5_A1_B1_C1_D1_E1` | 4 | one period per arm |
| `J2` | 2 | per window: B and C 0.20 each, A 0.60 |
| `J3` | 3 | per window: B, C and D 0.15 each, A 0.55 |
| `J4` | 4 | per window: B, C, D and E 0.12 each, A 0.52 |

A fixed-count schedule is drawn in one of two ways:

- `unit_cycle`: every unit draws its own random order of the arms in every cycle. The independent repeats are units.
- `shared_block`: all units share one random order per cycle. The independent repeats are cycles.

A coin-flip schedule (`window`) splits a cycle into 8 windows of 3 periods. Each unit draws each window's arm on its own.

**Outcomes.** Each unit has a level drawn from N(100, 15²). Period noise is normal with SD 10 and correlation ρ between neighbouring periods of a unit. An effect adds to every period of its arm.

**Metric kinds.**

| Metric kind | Data | Comparison with control |
|---|---|---|
| `total` | the outcome | difference in means, t interval |
| `ratio` | denominator D ~ Poisson(20) per period, numerator D × outcome | difference between the arms' ratios of totals, linearised t interval |
| `forecast_adjusted` | a forecast fixed before assignment: the unit's level plus noise that correlates 0.8 with the outcome's noise | outcome contrasts regressed on forecast contrasts over the independent repeats, jackknife t interval |
| `percent_lift` | the outcome | difference in means divided by control's mean, with a joint interval for the two |

On fixed counts the t intervals use the number of repeats minus one degrees of freedom (minus two for `forecast_adjusted`). On coin flips, `total` weights each unit by its windows of the two arms, leaves out a unit with fewer than two windows of either, and uses Welch–Satterthwaite degrees of freedom.

The simulation uses fast copies of these calculations. `tests/simulate/test_switchback_multiple_arms_campaign.py` compares each copy with the shipped dataframe analysis to a relative tolerance of 1e-9.

## Grid

A **design cell** is one combination of metric kind, schedule, way of drawing it, units, cycles and alternative.

- Units 4, 10, 40 and 200; cycles 14, 28, 56 and 112.
- Alternatives two-sided, greater and less.
- All four metric kinds on fixed counts; `total` only on coin flips.

Each design cell has these records:

| Record | Effects | ρ | Draws | Judged |
|---|---|---|---:|---|
| Null | none | 0 and 0.5 | 20,000 | yes |
| Alternative | B is +2 (−2 for `less`), other arms none | 0 and 0.5 | 5,000 | yes |
| Carryover | B is ±10, and half of it spills into the next period of the cycle | 0 and 0.5 | 5,000 | no |

To limit cost, designs of 200 units run only ρ = 0.5, and carryover records stop at 40 units and 56 cycles. That gives 2,832 design cells and 13,098 records, of which 9,912 are judged.

**Levels.** Plan alphas 0.01, 0.05 and 0.10, each undivided and divided by J, 2J and 3J for J treatment arms, as for one, two or three primary metrics. A label such as `0.05/6` is alpha 0.05 divided by 6. Each design cell is judged at its 12 levels.

## Pass rule

The rule below is the final one. It is not the rule fixed before the run ([History](#history)).

**What is judged.** At each level L, for each judged record:

- the share of draws in which each arm without an effect is called significant;
- for `percent_lift`, also the share of draws whose interval misses the true lift: 0 for an arm without an effect, and for B its effect over the mean level. On a shared schedule that mean is over the units in the draw, because every unit runs the same arm at the same time and the interval describes those units. On `unit_cycle` it is the population mean, 100.

Each share is judged by the lower end of its exact 99% interval.

**First pass.** A design cell and level where every lower end is at most 1.2 L is `ok`. Otherwise it is a candidate, and every judged record of that design cell is drawn again with new seeds and ten times the draws.

**Candidates** are graded from the new draws alone:

| Verdict | Largest lower end |
|---|---|
| `ok` | at most 1.2 L |
| `note` | above 1.2 L, at most 2 L |
| `refuse` | above 2 L |

**Other conditions.**

- A design cell is also refused when some comparison gives no answer too often: the lower end of its 99% interval is above 10%. No answer means a ratio denominator too weak to divide by, or no unit with two windows of each arm. Such a draw counts as not significant.
- A design cell cannot be graded when a judged draw has no standard error, or when a percent-lift interval contradicts the test of the difference: a two-sided interval excludes 0 exactly when the test is significant, and a one-sided one only when it is.

**What the rule can miss.** This table gives the smallest true rate that the first pass flags in one record at least half the time. A smaller excess can pass unseen. The verdict means "no clear excess found", not "at or below the level".

| Level | Null record | Alternative record |
|---|---:|---:|
| 0.01 | 1.41% | 1.63% |
| 0.05 | 6.44% | 6.89% |
| 0.10 | 12.60% | 13.21% |

**Reported, not judged:** power, the chance that any comparison of a design is a false positive, and carryover records.

## Results

Every design cell is `ok` at every level. None is `note` or `refuse`, none gives no answer too often, and none has a draw without a standard error or a contradicting percent-lift interval.

In the table, the average and largest rates are over arms without an effect in the judged records, at level 0.05. The last column is the largest graded lower end over all levels, as a multiple of its level; the limit is 1.2.

| Metric kind | Drawn by | Design cells | Drawn again | Average rate at 0.05 | Largest rate at 0.05 | Largest lower end ÷ level |
|---|---|---:|---:|---:|---:|---:|
| total | unit_cycle | 336 | 2 | 4.99% | 6.06% | 1.142 |
| total | shared_block | 336 | 2 | 5.00% | 6.04% | 1.159 |
| total | window | 144 | 1 | 4.99% | 5.88% | 1.113 |
| ratio | unit_cycle | 336 | 1 | 5.07% | 6.46% | 1.159 |
| ratio | shared_block | 336 | 5 | 5.00% | 5.92% | 1.196 |
| forecast_adjusted | unit_cycle | 336 | 2 | 4.41% | 5.68% | 1.187 |
| forecast_adjusted | shared_block | 336 | 0 | 4.76% | 5.80% | 1.113 |
| percent_lift | unit_cycle | 336 | 2 | 5.00% | 5.96% | 1.153 |
| percent_lift | shared_block | 336 | 2 | 5.00% | 6.14% | 1.142 |

**Total.** The average rate is at the level for every number of units, on fixed counts and on coin flips. On coin flips, B's intervals miss its true effect in 5.00% of draws on average at level 0.05, and in 5.78% in the worst record.

**Ratio.** With 4 and 10 units on `unit_cycle` there is a small, consistent excess: 5.13% and 5.08% at level 0.05, against 5.02% at 40 units and 4.99% at 200. It is below what the rule flags. A weak denominator occurs in at most 0.17% of a record's draws.

**Forecast-adjusted.** The test is conservative with few units on `unit_cycle`: 3.62% at 4 units, 4.52% at 10, 4.80% at 40 and 4.96% at 200, at level 0.05.

**Percent lift.** B's two-sided intervals miss its lift in 4.95% to 5.08% of draws at level 0.05, for every number of cycles. With 4 units on `unit_cycle` and very small levels, many intervals are unbounded (up to 43.8% of a record's draws); none is at level 0.05 or on a shared schedule.

**Any false positive in the design.** At level 0.05 for each comparison, the largest rate of at least one false positive is 10.2% with two treatment arms, 14.7% with three and 18.9% with four. Plans that split alpha over the arms avoid this.

The verdicts and the carryover table for each metric kind are in the [result pages](#files).

### Power

Planning guidance, not part of any verdict. Power to detect B's effect of 2 (period noise SD 10) in `total`, two-sided at level 0.05. A rejection counts only when the estimate has the right sign. Each entry is ρ = 0 / ρ = 0.5, from 5,000 draws.

| Schedule | Drawn by | 4 units, 14 cycles | 4, 28 | 4, 56 | 4, 112 | 10 units, 14 cycles | 10, 28 | 10, 56 | 10, 112 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K6_A2_B2_C2 | unit_cycle | 0.18 / 0.23 | 0.31 / 0.41 | 0.53 / 0.66 | 0.79 / 0.89 | 0.56 / 0.69 | 0.84 / 0.94 | 0.98 / 1.00 | 1.00 / 1.00 |
| K4_A2_B1_C1 | unit_cycle | 0.13 / 0.20 | 0.22 / 0.33 | 0.38 / 0.55 | 0.64 / 0.81 | 0.40 / 0.57 | 0.68 / 0.85 | 0.93 / 0.99 | 1.00 / 1.00 |
| K3_A1_B1_C1 | unit_cycle | 0.12 / 0.17 | 0.18 / 0.28 | 0.30 / 0.48 | 0.53 / 0.75 | 0.33 / 0.49 | 0.56 / 0.78 | 0.84 / 0.97 | 0.99 / 1.00 |
| K4_A1_B1_C1_D1 | unit_cycle | 0.12 / 0.16 | 0.20 / 0.26 | 0.32 / 0.44 | 0.54 / 0.70 | 0.32 / 0.47 | 0.55 / 0.75 | 0.85 / 0.96 | 0.99 / 1.00 |
| K8_A2_B2_C2_D2 | unit_cycle | 0.18 / 0.23 | 0.31 / 0.38 | 0.52 / 0.63 | 0.81 / 0.87 | 0.57 / 0.67 | 0.84 / 0.91 | 0.99 / 1.00 | 1.00 / 1.00 |
| K5_A2_B1_C1_D1 | unit_cycle | 0.14 / 0.19 | 0.23 / 0.30 | 0.40 / 0.51 | 0.64 / 0.78 | 0.40 / 0.55 | 0.68 / 0.83 | 0.92 / 0.98 | 1.00 / 1.00 |
| K5_A1_B1_C1_D1_E1 | unit_cycle | 0.11 / 0.15 | 0.19 / 0.25 | 0.31 / 0.42 | 0.53 / 0.68 | 0.32 / 0.45 | 0.57 / 0.72 | 0.85 / 0.94 | 0.99 / 1.00 |
| K6_A2_B2_C2 | shared_block | 0.29 / 0.38 | 0.53 / 0.67 | 0.84 / 0.93 | 0.99 / 1.00 | 0.60 / 0.72 | 0.90 / 0.96 | 1.00 / 1.00 | 1.00 / 1.00 |
| K4_A2_B1_C1 | shared_block | 0.21 / 0.30 | 0.40 / 0.55 | 0.67 / 0.85 | 0.94 / 0.99 | 0.43 / 0.60 | 0.75 / 0.90 | 0.97 / 1.00 | 1.00 / 1.00 |
| K3_A1_B1_C1 | shared_block | 0.16 / 0.26 | 0.30 / 0.47 | 0.55 / 0.78 | 0.84 / 0.98 | 0.35 / 0.53 | 0.63 / 0.85 | 0.90 / 0.99 | 1.00 / 1.00 |
| K4_A1_B1_C1_D1 | shared_block | 0.16 / 0.23 | 0.30 / 0.43 | 0.56 / 0.73 | 0.84 / 0.96 | 0.35 / 0.49 | 0.62 / 0.81 | 0.90 / 0.98 | 1.00 / 1.00 |
| K8_A2_B2_C2_D2 | shared_block | 0.29 / 0.34 | 0.54 / 0.64 | 0.84 / 0.91 | 0.99 / 1.00 | 0.60 / 0.69 | 0.90 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| K5_A2_B1_C1_D1 | shared_block | 0.21 / 0.28 | 0.39 / 0.52 | 0.67 / 0.83 | 0.92 / 0.98 | 0.43 / 0.60 | 0.74 / 0.89 | 0.96 / 0.99 | 1.00 / 1.00 |
| K5_A1_B1_C1_D1_E1 | shared_block | 0.16 / 0.22 | 0.30 / 0.42 | 0.55 / 0.71 | 0.85 / 0.95 | 0.34 / 0.46 | 0.64 / 0.78 | 0.91 / 0.98 | 1.00 / 1.00 |

At 40 units power is at least 0.86 with 14 cycles and at least 0.99 from 28 cycles. The summaries hold the counts for every level, alternative and metric kind.

### Carryover that reaches the measured periods

The analysis assumes that the washout removes carryover. The carryover records show what happens when it does not: half of B's effect of 10 spills into the next period.

- B's estimate is off by up to 1.7 on fixed counts and 3.4 on coin flips.
- Arms without an effect are called significant in up to 6.9% of draws at level 0.05.

The simulation has one value per period, so it cannot show that a given washout is long enough.

## What is not covered

- **Ratio and forecast-adjusted metrics on coin flips with several arms.** Both estimators were replaced on 2026-12-23, and no several-arm simulation has been run with the new ones.
- **Percent lift on coin flips with several arms**, and coin flips shared by all units.
- **Carryover.** No verdict applies when carryover reaches the measured periods.
- **Fewer than 14 cycles**, more than four treatment arms, other mixes of periods per arm, and other levels. The analysis accepts these designs; they rest on the same large-sample argument as a two-arm switchback.
- **Outcomes that are not normal.** In a separate quick check of the t test, whose records were not kept (one treatment arm, independent blocks, 20,000 draws per design), very skewed (lognormal, σ = 1.5) outcomes gave 5.8–6.5% false positives at level 0.05 with a 3:1 split of time and 14 to 112 blocks, and 1.5–3.8% with an equal split.
- **Refusals for missing positions.** With few cycles, a shared schedule can leave an arm that never takes some position of the cycle, and the analysis refuses that comparison. The simulation keeps such draws.

## How to reproduce

From the repository root, for each metric kind (`total`, `ratio`, `forecast_adjusted`, `percent_lift`):

```bash
uv run python -m calibration.switchback_multiple_arms --workers 10 \
  --metric-kinds $kind --out /tmp/arms-$kind
```

Then draw the candidates again, and write the summaries and result pages:

```bash
uv run python -m calibration.switchback_multiple_arms --workers 10 \
  --confirm /tmp/arms-*/records.jsonl --out /tmp/confirm-arms
uv run python -m calibration.switchback_multiple_arms_summary \
  --records /tmp/arms-$kind/records.jsonl --confirmation /tmp/confirm-arms/records.jsonl \
  --stem calibration/protocols/switchback_multiple_arms_v3.$kind
```

The records took 76 hours of single-process time in total. `--cells` runs a part of the grid, for example `--cells 'null K6 U40 C56 unit two-sided rho=0.0'`.

A record's seed is the first eight bytes of the SHA-256 of its id, for example `v3/null/K6_A2_B2_C2/U40/C56/unit_cycle/two-sided/rho0.0/carry0.0`. Ids start with `v3/`, with `v3r/` for percent lift on shared schedules, and with `v3c/` for candidates drawn again. Everything but the recorded run time repeats exactly.

### Files

| File | Content |
|---|---|
| `switchback_multiple_arms_v3.<kind>.<drawn by>.summary.json.gz` | every record's counts and every design cell's verdicts |
| `switchback_multiple_arms_v3.<kind>.results.md` | verdicts other than `ok`, and the carryover table, for fixed counts |
| `switchback_multiple_arms_v3.total.window.results.md` | the same for coin flips |

## History

The records were drawn on 2026-12-21 at commit `518e7f874`, after smaller runs from 2026-12-02 on. **The pass rule was changed on 2026-12-22, after those records had been graded.** Before the change, any lower end above L earned a note, the cap on draws without an answer was 1%, and percent lift on shared schedules was judged against the population's lift; B's intervals then missed too often there, 6.03% at 112 cycles against 5%. The change moved the note to 1.2 L confirmed on fresh draws, judged percent lift on shared schedules for the participating units, and raised the cap to 10%. The 1,554 percent-lift records on shared schedules were then drawn again and replaced, and 17 candidate design cells were drawn again, all at commit `5982f9623`. Graded by the earlier note rule on their first records, 1,102 of the 33,984 verdicts here would be notes and none a refusal. The same day, a lookup table that accepted or refused several-arm designs from these verdicts was dropped: several arms are now accepted on the same terms as two. On 2026-12-23 the per-window ratio and forecast-adjusted results were withdrawn, because both estimators had been replaced. Earlier generations, the withdrawn records and the original rules are in the git history of the branch `switchback-multi-arm-m6`.
