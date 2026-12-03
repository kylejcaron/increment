# Three-arm switchback evaluation: familywise error, partial-null error and power

Milestone 1 of the multiple-arms design (spec `2026-11-30-switchback-multiple-arms-design.md`, under the repository's design notes) for [#522](https://github.com/kylejcaron/increment/issues/522). It is a calibration study with no public API, run by `calibration/switchback_multiple_arms.py`. Sections below marked executed were written after the run from its records; everything above them was fixed before execution.

## Question

A fixed-count switchback with a shared control A and two treatment arms B and C gives two treatment-vs-control contrasts. Can each contrast be judged alone at its compiled level, with no excess false-positive error at the stated resolution, in realistic schedules (K positions per cycle, 2 to 8 weeks of daily cycles, 4 to 40 units), once the null arm's rejection is counted under an alternative?

The familywise false-positive rate over both comparisons is measured and reported beside the rule. It is not part of the rule. Power at the worthwhile effect is reported as planning guidance. Power never refuses a design.

## Law

- **Schedules.** Positions per cycle K and positions per arm: `K6_A2_B2_C2` (A 2, B 2, C 2), `K4_A2_B1_C1` (A 2, B 1, C 1), `K3_A1_B1_C1` (A 1, B 1, C 1). The fixed count of each arm is the same in every unit-cycle.
- **Grains.** `unit_cycle`: each unit-cycle receives an independent uniform permutation of the arm multiset. `shared_block`: every unit in a cycle receives one common permutation of it.
- **Outcomes.** Each unit has a level, N(100, 15²). Period noise is AR(1) with stationary SD 10 along the unit's cycle-major periods, with neighbouring-period correlation ρ.
- **Carryover.** A period's effect spills `c` times into the next position of the same cycle. No spill reaches the next cycle.
- **Effects.** Null: zero for A, B and C. Alternative: B has effect +2 with c = 0 and +10 with c = 0.5 (one period-noise SD), negative under `less`. A and C have zero effect.
- **Stress settings.** ρ ∈ {0, 0.5} and, under alternatives, c ∈ {0, 0.5}. Every design cell is judged at every stress setting.

## Estimator

For each treatment arm X ∈ {B, C} against A, let m be X's count per unit-cycle and k = m + A's count, so k − m is A's count.

- Per unit-cycle numerator: (k − m)·(sum of outcomes of X's positions) − m·(sum of outcomes of A's positions).
- Replicate value x: the numerator summed over the replicate's units or cycles, divided by (number of units or cycles summed) × m × (k − m). A replicate is a unit under `unit_cycle` and a cycle under `shared_block`.
- Point = mean of x over the n replicates. SE = sqrt(Σ(x − point)²) / sqrt(n(n − 1)). Degrees of freedom = n − 1. The p-value is the Student-t p for the declared alternative (two-sided, greater or less).
- A Monte Carlo draw whose SE is zero or non-finite is unavailable: its p is 1, a non-rejection, and it is recorded in `unavailable`. `passes` refuses any cell with an unavailable draw.

**Float64 parity contract.** The vectorised float64 contrast is pinned to the shipped fixed-count runtime route (point, SE, degrees of freedom and p-value) to relative tolerance 1e-9 on fixed inputs covering all three schedules, both comparisons, both grains and all three alternatives: `tests/simulate/test_switchback_multiple_arms_campaign.py`. It is not pinned by exact equality.

**Decision rule (per comparison).** Each comparison is judged alone at its compiled level and with no family: reject when p ≤ level. Plan α ∈ {0.01, 0.05, 0.10} is divided by n ∈ {1, 2, 4, 6} with the package's rounding-down division (`_conservative_divide`). That gives twelve level keys, listed under the frozen grid. A primary metric's split is primaries × arms; a guardrail takes n = 1.

## Counting rule

- **Null comparison** (effect 0), two-sided test: a rejection in either direction counts. The shipped decision rejects on both sides.
- **Null comparison** under one-sided tests: a rejection in the declared direction counts. Its p-value is small only in that direction.
- **Non-null comparison** (power): a rejection counts only when the point estimate has the sign of the effect. A significant estimate in the wrong direction is not power.
- **Partial-null error:** the null arm's counted rejection under an alternative record, by the same rule.
- **Familywise false-positive rate** (reported, not judged): the proportion of Monte Carlo draws in which any counted null-arm comparison rejected.

## Frozen grid and anchor cells

A **design cell** is (schedule, units, cycles, grain, alternative). Each design cell has six records: for each ρ ∈ {0, 0.5}, one null record and two alternative records (c = 0 and c = 0.5).

- **Grid:** units {4, 10, 40} × cycles {14, 28, 56} × 3 schedules × 2 grains × 3 alternatives = 162 design cells. Null records run 20,000 Monte Carlo draws and alternative records 5,000. Total 972 records (324 null, 648 alternative).
- **Anchors:** units 60 and cycles 112 (16 weeks of daily cycles) × 3 schedules × 2 grains × 3 alternatives = 18 design cells. Same draw counts. Total 108 records (36 null, 72 alternative), judged by the same pass rule.
- **Evaluated levels (12 keys):**

| Key | Level | Key | Level | Key | Level |
|---|---:|---|---:|---|---:|
| 0.01 | 0.01 | 0.05 | 0.05 | 0.10 | 0.10 |
| 0.01/2 | 0.005 | 0.05/2 | 0.025 | 0.10/2 | 0.05 |
| 0.01/4 | 0.0025 | 0.05/4 | 0.0125 | 0.10/4 | 0.025 |
| 0.01/6 | 0.0016666… | 0.05/6 | 0.0083333… | 0.10/6 | 0.0166666… |

## Pass rule (validity only)

A design cell passes at a level when, across all six of its records at that level key:

- **Null records:** the 99% Clopper–Pearson lower bound of each comparison's type-I rate is at most the level. Both comparisons are judged.
- **Alternative records:** the 99% lower bound of the null arm's partial-null rate is at most the level.

The Clopper–Pearson interval is two-sided at 99% (tail 0.005 each side). The verdict reads "no excess detected at the stated resolution", never "at or below the level". Each level's detectable inflation q* is reported beside the verdict: the smallest true rejection rate the rule fails with probability at least 1/2. q* is frozen here: the 20,000-draw column is pinned by `test_detection_resolution_matches_the_protocol_table`, and the 5,000-draw column is `detectable_inflation(level, reps=5000)`.

| Level key | Level | q* (20,000 draws, null) | q* (5,000 draws, partial null) |
|---|---:|---:|---:|
| 0.01 | 0.01 | 0.0119 | 0.0139 |
| 0.01/2 | 0.005 | 0.0064 | 0.0079 |
| 0.01/4 | 0.0025 | 0.0035 | 0.0045 |
| 0.01/6 | 0.0016666… | 0.0025 | 0.0035 |
| 0.05 | 0.05 | 0.0540 | 0.0583 |
| 0.05/2 | 0.025 | 0.0279 | 0.0309 |
| 0.05/4 | 0.0125 | 0.0146 | 0.0169 |
| 0.05/6 | 0.0083333… | 0.0101 | 0.0119 |
| 0.10 | 0.1 | 0.1055 | 0.1111 |
| 0.10/2 | 0.05 | 0.0540 | 0.0583 |
| 0.10/4 | 0.025 | 0.0279 | 0.0309 |
| 0.10/6 | 0.0166666… | 0.0191 | 0.0217 |

## Admission and gate (frozen)

- **Admission table.** One row per passing grid design cell (schedule, grain, alternative, level key, units, cycles) that is upward-closed: every grid cell with at least its units and at least its cycles, the same schedule, grain, alternative and level key, also passed. A passing cell that is not upward-closed is listed with its bounds and not admitted. Each row records `unbounded`: whether the anchor cell for its schedule, grain, alternative and level key passed. The anchor results are listed for every (schedule, grain, alternative, level key), passed or not.
- **Gate.** Pass: the admission table has at least one upward-closed row. Fail: it has none, and the case is recorded: (a) no grid cell passed, or (b) some grid cells passed but none was upward-closed. Low power never makes the verdict fail. A design cell that `passes` refuses (an unavailable draw) counts as not passing: it is not admitted, cannot support upward closure, and is listed with its unavailable counts.
- **Recorded rows.** The gate records which schedules, grains and levels gained admission rows. That set is Milestone 2's scope.

## Reproduction

- **Code:** campaign code at commit `8afcfbe8` on branch `switchback-multiple-arms-eval`. The commit that adds this protocol's frozen sections changes no code.
- **Command** (from the worktree root; drop `agent-slots -j 6 --` where it is not installed):

  ```bash
  agent-slots -j 6 -- uv run python -m calibration.switchback_multiple_arms --out /tmp/switchback-multiple-arms-2026-12-02
  ```

  The run writes `records.jsonl` (1,080 lines, one per cell, in grid-then-anchor order) and exits 0. The output directory must not already contain `records.jsonl`.
- **Seeds.** For a cell id (the string `kind/schedule/U<units>/C<cycles>/<grain>/<alternative>/rho<ρ>/carry<c>`), seed = the first eight bytes of its SHA-256 digest, read as a big-endian unsigned integer, passed to `numpy.random.default_rng`. Example: `null/K6_A2_B2_C2/U40/C56/unit_cycle/two-sided/rho0.0/carry0.0`. ρ and c are written as Python float repr (`0.0`, `0.5`), never `0` or `0.50`.
- **Chunks.** Monte Carlo draws run in chunks of `max(1, floor(2,000,000 / (units × cycles × K)))`. Each chunk draws the schedule, then the period innovations, then the unit levels, all from one generator, so the chunk size is part of the derivation. It is recorded per record as `chunk`.
- **Level rounding.** Level keys are computed with `increment.compatibility._conservative_divide`.

## Executed results

_To be written after the run._

## Admission table

_To be written after the run._

## Power table (planning guidance)

_To be written after the run._

## Assumptions

_To be written after the run._

## Verdict

_To be written after the run._
