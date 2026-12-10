# Three-arm switchback evaluation: familywise error, partial-null error and power

Milestone 1 of the multiple-arms design for [#522](https://github.com/kylejcaron/increment/issues/522). It is a calibration study with no public API, run by `calibration/switchback_multiple_arms.py`. Executed results and every section after it were written after the run. The sections before it were fixed before execution, except for the amendments that Reproduction lists (made during and after the run).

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

The Clopper–Pearson interval is two-sided at 99% (tail 0.005 each side). The verdict reads "no excess detected at the stated resolution", never "at or below the level". Each level's detectable inflation q* is reported beside the verdict: the smallest true rejection rate the rule fails with probability at least 1/2. q* is frozen here: both columns are pinned by `test_detection_resolution_matches_the_protocol_table`, at 20,000 draws (null) and 5,000 draws (partial null).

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

- **Code:** the campaign module `calibration/switchback_multiple_arms.py` at commit `8afcfbe8` (started from `7a404ee4`), as it stood when the run started (2026-12-03 00:59 UTC). The protocol's frozen sections were amended during the run (2026-12-03 01:25 UTC): the q* table was added, "replicate" was renamed "Monte Carlo draw", a clause was added that `passes` refuses a design cell with an unavailable draw, and the seed and chunk wording was clarified. That amendment changed no code. Since the run, `familywise_error` dropped an unused `point` argument and `_EXPECTED_SETS` was renamed `EXPECTED_SETS`; the rejection counts are unchanged and no output changed. No record had an unavailable draw and no cell was refused, so the amendment changed no verdict.
- **Command** (from the worktree root):

  ```bash
  uv run python -m calibration.switchback_multiple_arms --out /tmp/switchback-multiple-arms-2026-12-02
  ```

  The run writes `records.jsonl` (1,080 lines, one per cell, in grid-then-anchor order) and exits 0. The output directory must not already contain `records.jsonl`.
- **Seeds.** For a cell id (the string `kind/schedule/U<units>/C<cycles>/<grain>/<alternative>/rho<ρ>/carry<c>`), seed = the first eight bytes of its SHA-256 digest, read as a big-endian unsigned integer, passed to `numpy.random.default_rng`. Example: `null/K6_A2_B2_C2/U40/C56/unit_cycle/two-sided/rho0.0/carry0.0`. ρ and c are written as Python float repr (`0.0`, `0.5`), never `0` or `0.50`.
- **Chunks.** Monte Carlo draws run in chunks of `max(1, floor(2,000,000 / (units × cycles × K)))`. Each chunk draws the schedule, then the period innovations, then the unit levels, all from one generator, so the chunk size is part of the derivation. It is recorded per record as `chunk`.
- **Level rounding.** Level keys are computed with `increment.compatibility._conservative_divide`.
- **Summary and admission table.** Generated from the raw records by `uv run python -m calibration.switchback_multiple_arms_summary --records <out>/records.jsonl --summary calibration/protocols/switchback_multiple_arms.summary.json --admission calibration/protocols/switchback_multiple_arms.admission.md`. The builder counts a design cell that `passes` refuses (an unavailable draw) as not passing and lists its unavailable counts under `refused`; `design_cells` raises on a design cell without one null and one alternative record per rho and carryover, `error_table` raises on any unavailable draw, and `admission` raises on an admission group without its full grid. `tests/simulate/test_switchback_multiple_arms_summary.py` recomputes the per-cell verdicts, grid pass counts, error table and admission counts from the committed summary.
- **Edits after the run began.** Commit `21435f9f` added the summary builder and the admission table after the run; both read the records and change no value. Commit `7f3d402b` pinned the detection resolution at both draw counts (5,000 and 20,000) in the campaign test. Commit `37494a3c` reworded the sentence after the q* table to name the test that pins both columns, and corrected the amendment record, the error table, the familywise note, the carryover paragraph and the executed-results text. Commit `1a046585` added the builder's refusal guards. Commit `f3b570c4` recorded the units-trend scope: the Milestone 2 cap that admits shared_block designs only up to 40 units. That cap narrows the Milestone 2 scope that the frozen Recorded rows rule sets; it changes no record and no gate verdict. Commit `19dfa6a6` added a synthetic test that the summary keeps each count slot in order. Commit `5462a76a` counted a design cell with an unavailable draw as not passing, as the gate rule states, and listed its unavailable counts under `refused`; no record had an unavailable draw, so no verdict changed. Commit `7c79cdc1` applied the 40-unit cap to the Unbounded column of the admission table; no frontier row changed. Commit `d17fe039` reworded the familywise and units-trend paragraphs; it changed no record, gate count or verdict. Commit `1e79e5ea` made `error_table` raise on an unavailable draw and documented `refused` in the summary's count order; no count or verdict changed. Commit `0bfcc339` dropped the unused `point` argument of `familywise_error`, merged its two sign tests and renamed a small-cell null test; no output changed. Commit `105683e8` made the admission frontier list only groups with an admitted cell; all 216 groups have one, so no frontier row or count changed, and the not-upward-closed section is labelled by rows. Commit `ffd8142e` renamed `_EXPECTED_SETS` to `EXPECTED_SETS`; no value changed. The 40-unit cap is the one change that bears on frozen text: it narrows the Milestone 2 scope under the Recorded rows rule and changes the Unbounded column for shared_block groups above 40 units (`f3b570c4`, `7c79cdc1`). It changes no record and no gate verdict. The other changes alter no frozen rule, record or verdict.

## Executed results

Run: `uv run python -m calibration.switchback_multiple_arms --out /tmp/switchback-multiple-arms-2026-12-02`, with the campaign code Reproduction describes. The protocol was amended during the run (2026-12-03 01:25 UTC), as Reproduction lists. Exit 0; wall 3,820.85 s on the shared machine. K3 and K4 per-arm cost was not measured separately, so the runtime split between schedules is unknown.

Records: 1,080 (grid 972, anchor 108; null 360, alternative 720). Refused design cells: 0. Unavailable draws: 0 in every record.

Design cells: 180 (162 grid, 18 anchor), six records each. `calibration/protocols/switchback_multiple_arms.summary.json` (498,398 bytes) lists every record's identifiers, seed, chunk, draws, bias and wall time, and its integer rejection counts per level key (`counts`: k for comparison B, k for C, and the familywise count). It also lists every design cell's verdict per level with its largest rule-statistic lower bound. The error table, the grid pass counts, the per-cell verdicts and the admission counts in this section are recomputed from those counts by `calibration/switchback_multiple_arms_summary.py` and checked by `tests/simulate/test_switchback_multiple_arms_summary.py`. The bias, carryover-growth, units-trend and familywise-ratio figures in the rest of this section are computed from the same records and are not separately tested. The raw `records.jsonl` (5.3 MB) is over the 500 KB limit for added files and is not committed; the command above regenerates it.

Grid pass counts (cells passing of 9 unit-by-cycle cells per schedule, grain and alternative):

| Schedule | Grain | Alternative | 0.01 | 0.01/2 | 0.01/4 | 0.01/6 | 0.05 | 0.05/2 | 0.05/4 | 0.05/6 | 0.10 | 0.10/2 | 0.10/4 | 0.10/6 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K6_A2_B2_C2 | unit_cycle | two-sided | 8 | 9 | 8 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| K6_A2_B2_C2 | unit_cycle | greater | 9 | 9 | 8 | 8 | 9 | 8 | 9 | 9 | 8 | 9 | 8 | 9 |
| K6_A2_B2_C2 | unit_cycle | less | 9 | 9 | 9 | 9 | 8 | 8 | 9 | 9 | 7 | 8 | 8 | 9 |
| K6_A2_B2_C2 | shared_block | two-sided | 9 | 9 | 8 | 9 | 8 | 8 | 9 | 9 | 9 | 8 | 8 | 9 |
| K6_A2_B2_C2 | shared_block | greater | 9 | 9 | 8 | 9 | 8 | 9 | 9 | 9 | 6 | 8 | 9 | 9 |
| K6_A2_B2_C2 | shared_block | less | 9 | 9 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 9 | 8 | 8 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 9 | 8 | 7 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| K4_A2_B1_C1 | unit_cycle | greater | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| K4_A2_B1_C1 | unit_cycle | less | 9 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
| K4_A2_B1_C1 | shared_block | two-sided | 6 | 6 | 6 | 6 | 7 | 7 | 6 | 5 | 7 | 7 | 7 | 6 |
| K4_A2_B1_C1 | shared_block | greater | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| K4_A2_B1_C1 | shared_block | less | 9 | 8 | 8 | 9 | 8 | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 9 | 9 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 9 | 8 | 9 |
| K3_A1_B1_C1 | unit_cycle | greater | 9 | 9 | 9 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 9 | 9 |
| K3_A1_B1_C1 | unit_cycle | less | 8 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 7 | 8 | 9 | 9 |
| K3_A1_B1_C1 | shared_block | two-sided | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| K3_A1_B1_C1 | shared_block | greater | 9 | 8 | 9 | 8 | 9 | 8 | 9 | 8 | 9 | 9 | 8 | 9 |
| K3_A1_B1_C1 | shared_block | less | 7 | 8 | 9 | 9 | 9 | 8 | 8 | 8 | 9 | 9 | 8 | 8 |

Anchor verdicts (60 units, 112 cycles; pass or fail per design cell):

| Schedule | Grain | Alternative | 0.01 | 0.01/2 | 0.01/4 | 0.01/6 | 0.05 | 0.05/2 | 0.05/4 | 0.05/6 | 0.10 | 0.10/2 | 0.10/4 | 0.10/6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K6_A2_B2_C2 | unit_cycle | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K6_A2_B2_C2 | unit_cycle | greater | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K6_A2_B2_C2 | unit_cycle | less | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K6_A2_B2_C2 | shared_block | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K6_A2_B2_C2 | shared_block | greater | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K6_A2_B2_C2 | shared_block | less | fail | pass | pass | pass | pass | pass | pass | fail | pass | pass | pass | pass |
| K4_A2_B1_C1 | unit_cycle | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K4_A2_B1_C1 | unit_cycle | greater | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | fail |
| K4_A2_B1_C1 | unit_cycle | less | pass | fail | pass | pass | pass | fail | pass | fail | pass | pass | fail | pass |
| K4_A2_B1_C1 | shared_block | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K4_A2_B1_C1 | shared_block | greater | pass | pass | pass | pass | pass | pass | pass | pass | fail | pass | pass | pass |
| K4_A2_B1_C1 | shared_block | less | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | unit_cycle | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | unit_cycle | greater | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | unit_cycle | less | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | shared_block | two-sided | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | shared_block | greater | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| K3_A1_B1_C1 | shared_block | less | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

Error by level (grid: 162 design cells; anchor: 18 design cells; each design cell six records). Null rates use 20,000 draws; partial-null rates use 5,000 draws:

| Level key | Level | Null grid max familywise | Null grid max type-I | Null grid max type-I CI99 lower | Partial-null grid max | Partial-null grid max CI99 lower | Null anchor max familywise | Null anchor max type-I | Partial-null anchor max | Grid cells passing | Anchor cells passing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.01 | 0.0218 | 0.0122 | 0.0103 | 0.0218 | 0.0168 | 0.0211 | 0.0117 | 0.0144 | 155/162 | 17/18 |
| 0.01/2 | 0.005 | 0.0117 | 0.0065 | 0.0051 | 0.0142 | 0.0103 | 0.0115 | 0.0065 | 0.0076 | 155/162 | 17/18 |
| 0.01/4 | 0.0025 | 0.0062 | 0.0037 | 0.0026 | 0.0092 | 0.0061 | 0.0062 | 0.0032 | 0.0044 | 152/162 | 18/18 |
| 0.01/6 | 0.0016667 | 0.0046 | 0.0026 | 0.0018 | 0.0076 | 0.0048 | 0.0042 | 0.0023 | 0.0034 | 157/162 | 18/18 |
| 0.05 | 0.05 | 0.0996 | 0.0545 | 0.0504 | 0.0644 | 0.0558 | 0.0979 | 0.0530 | 0.0572 | 154/162 | 18/18 |
| 0.05/2 | 0.025 | 0.0511 | 0.0281 | 0.0252 | 0.0388 | 0.0321 | 0.0509 | 0.0281 | 0.0294 | 153/162 | 17/18 |
| 0.05/4 | 0.0125 | 0.0267 | 0.0147 | 0.0126 | 0.0238 | 0.0186 | 0.0262 | 0.0145 | 0.0168 | 157/162 | 18/18 |
| 0.05/6 | 0.0083333 | 0.0187 | 0.0103 | 0.0086 | 0.0184 | 0.0139 | 0.0181 | 0.0103 | 0.0128 | 156/162 | 16/18 |
| 0.10 | 0.1 | 0.1910 | 0.1069 | 0.1013 | 0.1186 | 0.1071 | 0.1862 | 0.1051 | 0.1118 | 152/162 | 17/18 |
| 0.10/2 | 0.05 | 0.0996 | 0.0545 | 0.0504 | 0.0644 | 0.0558 | 0.0979 | 0.0530 | 0.0572 | 154/162 | 18/18 |
| 0.10/4 | 0.025 | 0.0511 | 0.0281 | 0.0252 | 0.0388 | 0.0321 | 0.0509 | 0.0281 | 0.0294 | 153/162 | 17/18 |
| 0.10/6 | 0.0166667 | 0.0355 | 0.0191 | 0.0166 | 0.0278 | 0.0222 | 0.0349 | 0.0194 | 0.0206 | 157/162 | 17/18 |

The familywise column is not judged (Counting rule). Against each row's own level, the null grid's maximum familywise rate is between 1.9 and 2.8 times the level: 1.91 times at 0.10 (0.1910) and 2.76 times at 0.01/6 (0.0046 against 0.0016667). Nine of the twelve keys exceed twice the level. Over the 360 full-null design records, the mean ratio of familywise rate to level is 1.75 at 0.10, 1.82 at 0.05, 1.91 at 0.01 and 1.96 at 0.01/6. For two comparisons each at level α with shared control, the familywise rate is 2α − P(both reject), so the expected ratio is about 1.8 to 2.0 (an estimate from that formula, not computed from the records). A union bound gives at most twice the level for two comparisons each at its level, whatever their dependence, so a ratio above two needs at least one comparison above its level in some cell. The null grid's type-I maxima show such cells (0.0122 against 0.01, 0.0545 against 0.05). At 0.01/6 the two-comparison expectation 2α − P(both reject) gives about 65 rejections in 20,000 draws (SD about 8). The mean over the 360 null records is 65.3 (sample SD 7.9). The largest, 92 rejections at `null/K6_A2_B2_C2/U4/C14/unit_cycle/greater/rho0.0/carry0.0`, is 3.3 binomial SDs (SD 8.1) above that mean. A seeded check (numpy `default_rng(0)`, 100,000 replicates, each the largest of 360 Binomial(20,000, 65.3/20,000) counts) gives a mean largest count of 90.2 (5–95 percent range 85–97) and reaches at least 92 in 31 percent of replicates, so the largest record is consistent with sampling across the 360 records. The familywise rate is reported, not judged.

Bias (estimate minus the true B effect, alternative records): with c = 0 every record lies within ±0.066 of zero (largest |bias| 0.0657, K4 unit_cycle). With c = 0.5 and a B effect of +10, the estimate is biased toward zero: for the `greater` alternative the mean bias is −0.83 (K6), −1.25 (K4) and −1.66 (K3), with largest |bias| 0.85, 1.27 and 1.69. That is 8 to 17 percent of the effect. The pass rule does not judge bias; this is a property of the frozen estimator under carryover.

Carryover growth with units. For K4_A2_B1_C1, shared_block, two-sided, at key 0.05 with c = 0.5 (alternative records; C is the null arm, 5,000 draws), the C type-I rate rises with units at 14 cycles: 0.0498 at 4 units (249 rejections), 0.0462 at 10 units (231) and 0.0634 at 40 units (317) for ρ = 0; for ρ = 0.5 it is 0.0506, 0.0552 and 0.0644 (253, 276, 322). At c = 0 the rates are 0.0514, 0.0472 and 0.0480 for ρ = 0. The 40-unit cells at 14 and 28 cycles fail the rule at key 0.05 (lower bounds 0.0558 and 0.0519 against 0.05); 40 units at 56 cycles passes (0.0477). The 4- and 10-unit cells pass at every cycle count. The group's admitted rows therefore start at (4, 56) at keys 0.01, 0.05 and 0.10. The grid does not bound this group's error in units at 14 or 28 cycles, and its admitted rows rest on the 40-unit cell at 56 cycles. The cells are reported as computed, not rerun.

Units trend and the Milestone 2 scope. In shared schedules each cycle's C-vs-A value carries an order-dependent spill shift, shared by the roster. Noise in that value shrinks as units grow, but the shift does not, so with few cycles the t-test over-rejects. This shows in shared_block groups, for example K3_A1_B1_C1 less and K4_A2_B1_C1 two-sided. At 14 cycles, carryover 0.5 and 40 units, K3 less fails seven keys (0.01, 0.01/2, 0.05/2, 0.05/4, 0.05/6, 0.10/4, 0.10/6) and K4 two-sided fails all twelve. Their mean ratio of C type-I rate to level over all twelve keys and both ρ values is 0.897 at 10 units and 1.200 at 40 for K3 less, and 1.085 and 1.982 for K4 two-sided. K4 greater runs the other way (0.762 at 10 units, 0.541 at 40), so its one-sided groups are conservative. At ρ = 0 and 14 cycles the K4 two-sided C type-I rate is 0.0634 at 40 units against 0.0498 at 4 units. The anchor at (60, 112) raises both axes at once and cannot detect the trend. unit_cycle shows no units trend in the grid. Milestone 2 therefore admits shared_block designs only up to 40 units: their cycles are unbounded where the anchor passed and stop at the grid's 56 where it failed. unit_cycle designs are unbounded on both axes where the anchor passed. For groups whose anchor failed, the admitted rows stay within the grid. The admission table applies the cap: its Unbounded column reads `yes, units ≤ 40` for a shared_block group whose anchor passed (commit `7c79cdc1`).

No design cell was refused, and no draw was unavailable.

## Admission table

Admitted rows: 216 (schedule, grain, alternative, level key) groups have at least one admitted grid cell. Of the 1,944 grid rows (162 cells × 12 keys), 1,689 are admitted (upward-closed), 166 pass but are not upward-closed and are not admitted, and 89 fail. The minimal admitted (units, cycles) cells for each group, and every passing-but-not-upward-closed row, are in `calibration/protocols/switchback_multiple_arms.admission.md`, generated from the summary. The gate-level summary is below.

| Schedule | Grain | Levels with admitted rows |
|---|---|---|
| K6_A2_B2_C2 | unit_cycle | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |
| K6_A2_B2_C2 | shared_block | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |
| K4_A2_B1_C1 | unit_cycle | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |
| K4_A2_B1_C1 | shared_block | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |
| K3_A1_B1_C1 | unit_cycle | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |
| K3_A1_B1_C1 | shared_block | 0.01, 0.01/2, 0.01/4, 0.01/6, 0.05, 0.05/2, 0.05/4, 0.05/6, 0.10, 0.10/2, 0.10/4, 0.10/6 |

Admitted groups whose anchor failed (`unbounded = no`; 8 rows, each with admitted grid cells): K6_A2_B2_C2 shared_block less at 0.01 and 0.05/6; K4_A2_B1_C1 unit_cycle greater at 0.10/6; K4_A2_B1_C1 unit_cycle less at 0.01/2, 0.05/2, 0.05/6 and 0.10/4; K4_A2_B1_C1 shared_block greater at 0.10.

## Power table (planning guidance)

Power for the B comparison: two-sided, effect +2, c = 0, sign-aware (a rejection counts only when the point estimate has the sign of the effect), 5,000 draws per record. Columns give ρ = 0 and ρ = 0.5 at the 0.05 and 0.05/6 keys. Null-arm rates are in the error table.

| Schedule | Grain | Units | Cycles | Power 0.05 rho0 | Power 0.05 rho0.5 | Power 0.05/6 rho0 | Power 0.05/6 rho0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| K6_A2_B2_C2 | unit_cycle | 4 | 14 | 0.1886 | 0.2316 | 0.0352 | 0.0494 |
| K6_A2_B2_C2 | unit_cycle | 4 | 28 | 0.3210 | 0.4010 | 0.0750 | 0.1028 |
| K6_A2_B2_C2 | unit_cycle | 4 | 56 | 0.5330 | 0.6486 | 0.1574 | 0.2106 |
| K6_A2_B2_C2 | unit_cycle | 10 | 14 | 0.5578 | 0.7006 | 0.2362 | 0.3544 |
| K6_A2_B2_C2 | unit_cycle | 10 | 28 | 0.8478 | 0.9348 | 0.5172 | 0.6848 |
| K6_A2_B2_C2 | unit_cycle | 10 | 56 | 0.9872 | 0.9988 | 0.8752 | 0.9590 |
| K6_A2_B2_C2 | unit_cycle | 40 | 14 | 0.9976 | 1.0000 | 0.9708 | 0.9970 |
| K6_A2_B2_C2 | unit_cycle | 40 | 28 | 1.0000 | 1.0000 | 0.9998 | 1.0000 |
| K6_A2_B2_C2 | unit_cycle | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K6_A2_B2_C2 | unit_cycle | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K6_A2_B2_C2 | shared_block | 4 | 14 | 0.2748 | 0.3584 | 0.0922 | 0.1324 |
| K6_A2_B2_C2 | shared_block | 4 | 28 | 0.5250 | 0.6594 | 0.2384 | 0.3784 |
| K6_A2_B2_C2 | shared_block | 4 | 56 | 0.8442 | 0.9294 | 0.6092 | 0.7696 |
| K6_A2_B2_C2 | shared_block | 10 | 14 | 0.5980 | 0.7254 | 0.2766 | 0.4100 |
| K6_A2_B2_C2 | shared_block | 10 | 28 | 0.8964 | 0.9632 | 0.6860 | 0.8546 |
| K6_A2_B2_C2 | shared_block | 10 | 56 | 0.9978 | 0.9996 | 0.9736 | 0.9962 |
| K6_A2_B2_C2 | shared_block | 40 | 14 | 0.9920 | 0.9978 | 0.9250 | 0.9816 |
| K6_A2_B2_C2 | shared_block | 40 | 28 | 1.0000 | 1.0000 | 0.9996 | 1.0000 |
| K6_A2_B2_C2 | shared_block | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K6_A2_B2_C2 | shared_block | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K4_A2_B1_C1 | unit_cycle | 4 | 14 | 0.1444 | 0.1932 | 0.0292 | 0.0386 |
| K4_A2_B1_C1 | unit_cycle | 4 | 28 | 0.2236 | 0.3320 | 0.0476 | 0.0802 |
| K4_A2_B1_C1 | unit_cycle | 4 | 56 | 0.3938 | 0.5404 | 0.0970 | 0.1558 |
| K4_A2_B1_C1 | unit_cycle | 10 | 14 | 0.4062 | 0.5710 | 0.1458 | 0.2530 |
| K4_A2_B1_C1 | unit_cycle | 10 | 28 | 0.6860 | 0.8598 | 0.3388 | 0.5392 |
| K4_A2_B1_C1 | unit_cycle | 10 | 56 | 0.9276 | 0.9876 | 0.6744 | 0.8880 |
| K4_A2_B1_C1 | unit_cycle | 40 | 14 | 0.9658 | 0.9954 | 0.8472 | 0.9744 |
| K4_A2_B1_C1 | unit_cycle | 40 | 28 | 0.9994 | 1.0000 | 0.9954 | 1.0000 |
| K4_A2_B1_C1 | unit_cycle | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K4_A2_B1_C1 | unit_cycle | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K4_A2_B1_C1 | shared_block | 4 | 14 | 0.1964 | 0.2888 | 0.0548 | 0.0922 |
| K4_A2_B1_C1 | shared_block | 4 | 28 | 0.3818 | 0.5458 | 0.1604 | 0.2596 |
| K4_A2_B1_C1 | shared_block | 4 | 56 | 0.6620 | 0.8452 | 0.3904 | 0.6132 |
| K4_A2_B1_C1 | shared_block | 10 | 14 | 0.4254 | 0.6028 | 0.1720 | 0.2846 |
| K4_A2_B1_C1 | shared_block | 10 | 28 | 0.7472 | 0.9046 | 0.4550 | 0.7012 |
| K4_A2_B1_C1 | shared_block | 10 | 56 | 0.9650 | 0.9978 | 0.8660 | 0.9802 |
| K4_A2_B1_C1 | shared_block | 40 | 14 | 0.9464 | 0.9932 | 0.7584 | 0.9358 |
| K4_A2_B1_C1 | shared_block | 40 | 28 | 0.9994 | 1.0000 | 0.9950 | 1.0000 |
| K4_A2_B1_C1 | shared_block | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K4_A2_B1_C1 | shared_block | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K3_A1_B1_C1 | unit_cycle | 4 | 14 | 0.1112 | 0.1574 | 0.0222 | 0.0322 |
| K3_A1_B1_C1 | unit_cycle | 4 | 28 | 0.1920 | 0.2738 | 0.0418 | 0.0550 |
| K3_A1_B1_C1 | unit_cycle | 4 | 56 | 0.3224 | 0.4926 | 0.0712 | 0.1278 |
| K3_A1_B1_C1 | unit_cycle | 10 | 14 | 0.3252 | 0.4834 | 0.1080 | 0.1894 |
| K3_A1_B1_C1 | unit_cycle | 10 | 28 | 0.5688 | 0.7838 | 0.2426 | 0.4476 |
| K3_A1_B1_C1 | unit_cycle | 10 | 56 | 0.8428 | 0.9712 | 0.5174 | 0.8046 |
| K3_A1_B1_C1 | unit_cycle | 40 | 14 | 0.9100 | 0.9854 | 0.7200 | 0.9390 |
| K3_A1_B1_C1 | unit_cycle | 40 | 28 | 0.9954 | 0.9998 | 0.9678 | 0.9988 |
| K3_A1_B1_C1 | unit_cycle | 40 | 56 | 1.0000 | 1.0000 | 0.9998 | 1.0000 |
| K3_A1_B1_C1 | unit_cycle | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K3_A1_B1_C1 | shared_block | 4 | 14 | 0.1636 | 0.2386 | 0.0382 | 0.0694 |
| K3_A1_B1_C1 | shared_block | 4 | 28 | 0.3010 | 0.4762 | 0.1074 | 0.2126 |
| K3_A1_B1_C1 | shared_block | 4 | 56 | 0.5620 | 0.7740 | 0.2888 | 0.5196 |
| K3_A1_B1_C1 | shared_block | 10 | 14 | 0.3422 | 0.5396 | 0.1258 | 0.2414 |
| K3_A1_B1_C1 | shared_block | 10 | 28 | 0.6404 | 0.8490 | 0.3460 | 0.5966 |
| K3_A1_B1_C1 | shared_block | 10 | 56 | 0.9042 | 0.9898 | 0.7110 | 0.9474 |
| K3_A1_B1_C1 | shared_block | 40 | 14 | 0.8652 | 0.9816 | 0.6024 | 0.8684 |
| K3_A1_B1_C1 | shared_block | 40 | 28 | 0.9956 | 1.0000 | 0.9628 | 0.9994 |
| K3_A1_B1_C1 | shared_block | 40 | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| K3_A1_B1_C1 | shared_block | 60 | 112 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Assumptions

- **Between grid points.** Admission is judged on the 3 × 3 grid only. The admitted set is upward-closed by construction, and the rule assumes error does not rise with units or cycles between grid points. The grid contradicts that for shared_block groups: K4_A2_B1_C1 two-sided and K3_A1_B1_C1 less rise with units at 14 cycles under carryover 0.5 (Units trend). Milestone 2 therefore admits shared_block designs only up to 40 units (Units trend). No curve is fitted.
- **Above the grid.** Admission above the grid rests on the anchor (60 units, 112 cycles). For shared_block designs above the grid only cycles extend; units stay at or below 40 (Units trend). Eight admitted groups failed their anchor and are recorded `unbounded = no`; for them, error at the anchor scale is not shown to be controlled.
- **Partial-null settings.** The partial-null record is valid only at the tested settings: a B effect of +2 with c = 0, or +10 with c = 0.5; ρ ∈ {0, 0.5}; period SD 10; C with zero effect. Other effect sizes are not covered.
- **Carryover bias.** At c = 0.5 the B-vs-A estimate is biased toward zero (Executed results). The pass rule judges error only, so this does not change verdicts; power is reported at c = 0 only.
- **Power.** Power is sign-aware and reported as planning guidance. It does not refuse a design.
- **Cost.** K3 and K4 per-arm cost was not measured. The runtime split is unknown; the whole run took 3,820.85 s.

## Verdict

Gate: PASS. The admission table has 216 groups with at least one upward-closed admitted grid row, so the frozen gate passes. Every schedule and grain gained admitted rows at all twelve level keys (see the gate-level summary in the Admission table).

This verdict says the frozen rule judged these design cells to show no excess false-positive error at the stated resolution. It does not say any level is at or below its nominal value, and the familywise rate is reported, not judged. Eight admitted groups carry `unbounded = no` (their anchor failed), and the partial-null validity scope is limited as stated in Assumptions. The shared_block groups K4_A2_B1_C1 two-sided and K3_A1_B1_C1 less have error that rises with units under carryover 0.5 (Units trend). The Milestone 2 scope admits shared_block designs only up to 40 units, and admits unit_cycle designs unbounded on both axes where the anchor passed (Units trend).
